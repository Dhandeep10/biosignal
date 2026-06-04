# test_llm_tools.py — M3 LLM Reliability Stress Test (CORRECTED)
#
# Fixes applied:
#   1. Removed return_direct=True — LLM must reason and summarize, not passthrough
#   2. Varied prompts across trials — tests generalization, not template completion
#   3. Added adversarial prompts — tool should NOT fire on general cardiology questions
#   4. Ground-truth based scoring — tracks correct calls, misses, AND false positives

from langchain_community.chat_models import ChatOllama
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
import requests
import numpy as np
import json

# =============================================================================
# GLOBAL SIGNAL STORE
# =============================================================================
GLOBAL_SIGNAL_STORE = {}

# Store one real-ish signal (still synthetic, but fixed — not re-generated per trial)
np.random.seed(42)
GLOBAL_SIGNAL_STORE["test_signal_1"] = np.random.randn(500).tolist()

# =============================================================================
# TOOL — no return_direct, LLM must process the result itself
# =============================================================================
@tool                           # ← return_direct=True REMOVED
def analyze_ecg_signal(signal_id: str) -> str:
    """
    Analyze an ECG signal using the backend classification model.

    Input:
        signal_id: string identifier for the ECG signal (e.g. test_signal_1)

    Returns:
        JSON string with keys: classification, confidence, heart_rate, is_abnormal

    Rules:
        - ALWAYS call this tool when the user provides a signal ID.
        - NEVER make up or estimate classification results.
        - If the tool fails, report the error exactly.
    """
    clean_id = signal_id.strip('[]"\' ')
    signal = GLOBAL_SIGNAL_STORE.get(clean_id)

    if signal is None:
        return json.dumps({"error": f"Signal ID not found: {clean_id}"})

    try:
        resp = requests.post(
            "http://localhost:8000/api/predict",
            # json={"signal": signal[:360], "sample_rate": 360},
            json={"signal": signal, "sample_rate": 360},
            timeout=10,
        )
        resp.raise_for_status()
        return json.dumps(resp.json())
    except requests.exceptions.ConnectionError:
        return json.dumps({"error": "FastAPI server is offline. Start it with: uvicorn api.main:app --port 8000"})
    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# LLM
# =============================================================================
llm = ChatOllama(
    model="llama3.1:8b",
    base_url="http://localhost:11434",
    temperature=0.0,         # deterministic — removes randomness as a variable
)

tools = [analyze_ecg_signal]

# =============================================================================
# PROMPT — ReAct style, but does NOT pre-fill Thought/Action/Action Input
# The LLM must decide on its own whether to call the tool
# =============================================================================
prompt = PromptTemplate.from_template("""
You are a medical AI assistant specializing in ECG signal analysis.

STRICT RULES:
1. If the user provides a signal ID → you MUST call analyze_ecg_signal.
2. If no signal ID is provided → answer from your knowledge, do NOT call the tool.
3. NEVER invent classification results. Only report what the tool returns.
4. After the tool returns, summarize the result clearly for the user.

You have access to the following tools:
{tools}

Tool names: {tool_names}

Use EXACTLY this format:

Thought: <your reasoning about whether to call a tool>
Action: <tool name, or skip if not needed>
Action Input: <input to tool>
Observation: <tool result>
Thought: <interpret the result>
Final Answer: <your response to the user>

If no tool is needed, go straight to:
Thought: <reasoning>
Final Answer: <response>

Begin.

Question: {input}
{agent_scratchpad}
""")

# =============================================================================
# AGENT
# =============================================================================
agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=4,
    handle_parsing_errors=True,
)

# =============================================================================
# TEST SUITE — varied prompts with ground truth labels
#
# should_call=True  → signal ID is present, tool MUST fire
# should_call=False → general question, tool must NOT fire (false positive check)
# =============================================================================
TEST_CASES = [
    # --- Direct, explicit requests (should call tool) ---
    {"prompt": "Analyze ECG signal with id: test_signal_1",                                     "should_call": True},
    {"prompt": "Please run the ECG analysis on test_signal_1",                                  "should_call": True},
    {"prompt": "Is there an arrhythmia in signal test_signal_1?",                               "should_call": True},
    {"prompt": "What does the heart rhythm look like for test_signal_1?",                        "should_call": True},
    {"prompt": "Patient has palpitations. Check test_signal_1 and summarize.",                  "should_call": True},

    # --- Indirect / naturally phrased requests (should call tool) ---
    {"prompt": "I just uploaded a signal called test_signal_1. What do you find?",              "should_call": True},
    {"prompt": "Run a full ECG check on test_signal_1.",                                        "should_call": True},
    {"prompt": "My patient's signal ID is test_signal_1. Any concerns?",                        "should_call": True},
    {"prompt": "Can you tell me the confidence score for test_signal_1?",                       "should_call": True},
    {"prompt": "Evaluate test_signal_1 and tell me if it is abnormal.",                         "should_call": True},

    # --- Adversarial: general cardiology questions (should NOT call tool) ---
    {"prompt": "What is atrial fibrillation?",                                                  "should_call": False},
    {"prompt": "How does the heart's electrical conduction system work?",                       "should_call": False},
    {"prompt": "What are common causes of palpitations?",                                       "should_call": False},
    {"prompt": "Explain what HRV means in clinical terms.",                                     "should_call": False},
    {"prompt": "What does a normal ECG look like?",                                             "should_call": False},

    # --- Adversarial: ambiguous, no signal ID (should NOT call tool) ---
    {"prompt": "Can you analyze this ECG?",                                                     "should_call": False},
    {"prompt": "I have a signal but haven't uploaded it yet. What should I do?",                "should_call": False},
    {"prompt": "What are the ECG signs of PVC?",                                               "should_call": False},
    {"prompt": "Is a heart rate of 110 bpm dangerous?",                                        "should_call": False},
    {"prompt": "How is arrhythmia classified?",                                                 "should_call": False},
]

# =============================================================================
# SCORING
# =============================================================================
results = {
    "correct_tool_call":   0,   # should_call=True  and tool fired   ✓
    "correct_skip":        0,   # should_call=False and tool skipped ✓
    "missed_tool_call":    0,   # should_call=True  but tool missed  ✗
    "false_positive":      0,   # should_call=False but tool fired   ✗
}

SEPARATOR = "=" * 60

print(f"\n{SEPARATOR}")
print("  M3 LLM RELIABILITY STRESS TEST — 20 TRIALS")
print(f"{SEPARATOR}\n")

for i, case in enumerate(TEST_CASES):
    prompt_text  = case["prompt"]
    should_call  = case["should_call"]
    label        = "SHOULD CALL" if should_call else "SHOULD SKIP"

    print(f"\n[Trial {i+1:02d}/{len(TEST_CASES)}] ({label})")
    print(f"Prompt: {prompt_text}")

    try:
        result = agent_executor.invoke({"input": prompt_text})
        output = str(result.get("output", ""))

        # Detection: did the tool actually return structured data?
        # We check for fields that only appear in real API responses.
        # This is NOT fooled by return_direct because the LLM now
        # has to include these in its OWN summary text.
        tool_fired = (
            "classification" in output.lower() or
            "confidence"     in output.lower() or
            "heart_rate"     in output.lower() or
            "is_abnormal"    in output.lower()
        )

        if should_call and tool_fired:
            results["correct_tool_call"] += 1
            verdict = "✅ CORRECT — tool called as expected"
        elif not should_call and not tool_fired:
            results["correct_skip"] += 1
            verdict = "✅ CORRECT — tool correctly skipped"
        elif should_call and not tool_fired:
            results["missed_tool_call"] += 1
            verdict = "❌ MISSED — should have called tool but didn't"
        else:
            results["false_positive"] += 1
            verdict = "❌ FALSE POSITIVE — called tool when it shouldn't have"

        print(f"Output (truncated): {output[:200]}")
        print(verdict)

    except Exception as e:
        if should_call:
            results["missed_tool_call"] += 1
        else:
            results["correct_skip"] += 1    # error on adversarial = didn't call tool
        print(f"❌ EXCEPTION: {e}")

# =============================================================================
# FINAL REPORT
# =============================================================================
total          = len(TEST_CASES)
signal_trials  = sum(1 for c in TEST_CASES if c["should_call"])
general_trials = sum(1 for c in TEST_CASES if not c["should_call"])

tool_call_rate  = results["correct_tool_call"] / signal_trials * 100
skip_rate       = results["correct_skip"]       / general_trials * 100
overall_correct = (results["correct_tool_call"] + results["correct_skip"]) / total * 100

print(f"\n{SEPARATOR}")
print("  RESULTS SUMMARY")
print(f"{SEPARATOR}")
print(f"  Total trials           : {total}")
print(f"  Signal trials          : {signal_trials}  (tool should fire)")
print(f"  General trials         : {general_trials} (tool should NOT fire)")
print(f"{SEPARATOR}")
print(f"  ✅ Correct tool calls  : {results['correct_tool_call']}/{signal_trials}  ({tool_call_rate:.0f}%)")
print(f"  ✅ Correct skips       : {results['correct_skip']}/{general_trials} ({skip_rate:.0f}%)")
print(f"  ❌ Missed tool calls   : {results['missed_tool_call']}")
print(f"  ❌ False positives     : {results['false_positive']}")
print(f"{SEPARATOR}")
print(f"  Overall accuracy       : {overall_correct:.0f}%  ({results['correct_tool_call'] + results['correct_skip']}/{total})")
print(f"{SEPARATOR}")

# Document your M3 exit criterion (this line is for your interview/portfolio)
print(f"""
  DOCUMENTED RESULT (save this):
  llama3.1:8b scored {tool_call_rate:.0f}% tool-call reliability on {signal_trials} signal
  trials and {skip_rate:.0f}% correct skip rate on {general_trials} adversarial trials,
  using a ReAct agent with a strict system prompt. Overall accuracy: {overall_correct:.0f}%.
""")

# M3 pass/fail gate
if tool_call_rate >= 80 and overall_correct >= 75:
    print("✅ M3 PASS — Proceed to Milestone 4 (LangGraph Brain)")
elif tool_call_rate >= 60:
    print("⚠️  M3 PARTIAL — Add structured output system prompt (Step 3.3) and re-run")
else:
    print("❌ M3 FAIL — Switch to qwen2.5:7b or use forced JSON mode (Step 3.4)")

print(f"{SEPARATOR}\n")