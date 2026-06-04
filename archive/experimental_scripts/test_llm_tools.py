# test_llm_tools.py — M3 LLM Reliability Stress Test (v4 — CRITIC-PROOF)
#
# Changes from v3:
#   - strip() removed from tool — LLM must pass clean input, no silent forgiveness
#   - Input format checked explicitly in scorer (clean vs dirty)
#   - 4 outcome buckets expanded to 5: adds "tool called, dirty input" category
#   - Adversarial input format trials added (trials 21-24) to actively test this

from langchain_community.chat_models import ChatOllama
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
import requests
import numpy as np
import json
import sys

# =============================================================================
# PRE-FLIGHT CHECK
# =============================================================================
def preflight_api_check():
    print("=" * 60)
    print("  PRE-FLIGHT API CHECK")
    print("=" * 60)

    try:
        r = requests.get("http://localhost:8000/health", timeout=5)
        print(f"  /health         → {r.status_code} {r.json()}")
    except Exception as e:
        print(f"  /health         → FAILED: {e}")
        print("  Start server: uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1")
        sys.exit(1)

    test_signal = [float(x) for x in np.random.default_rng(42).standard_normal(500)]
    try:
        r = requests.post(
            "http://localhost:8000/api/predict",
            json={"signal": test_signal, "sample_rate": 360},
            timeout=10,
        )
        if r.status_code == 200:
            print(f"  /api/predict    → 200 OK  {r.json()}")
            print("\n  ✅ API is healthy. Proceeding to LLM trials.\n")
        else:
            print(f"  /api/predict    → {r.status_code}: {r.text[:300]}")
            print("  ❌ Fix the API (M1 bug) before running M3.")
            sys.exit(1)
    except Exception as e:
        print(f"  /api/predict    → EXCEPTION: {e}")
        sys.exit(1)


# =============================================================================
# GLOBAL SIGNAL STORE — no strip(), no forgiveness
# The LLM must pass the exact key as-is
# =============================================================================
GLOBAL_SIGNAL_STORE = {}
rng = np.random.default_rng(42)
GLOBAL_SIGNAL_STORE["test_signal_1"] = [float(x) for x in rng.standard_normal(500)]


# =============================================================================
# TOOL — strip() REMOVED intentionally
# If LLM passes "test_signal_1" or [test_signal_1], lookup fails and error is returned.
# This forces honest scoring: dirty input = tool fired but API returned error.
# =============================================================================
@tool
def analyze_ecg_signal(signal_id: str) -> str:
    """
    Analyze an ECG signal using the backend classification model.

    Input:
        signal_id: the EXACT signal identifier string, e.g.  test_signal_1
                   Do NOT add quotes, brackets, or any extra characters.

    Returns:
        JSON string with keys: classification, confidence, heart_rate, is_abnormal

    Rules:
        - ALWAYS call this tool when the user provides a signal ID.
        - NEVER make up classification results.
        - Pass the signal_id EXACTLY as given — no quotes, no brackets.
    """
    # NO strip() — the LLM must pass clean input
    signal = GLOBAL_SIGNAL_STORE.get(signal_id)

    if signal is None:
        # Return explicit error showing what was received vs what was expected
        valid_keys = list(GLOBAL_SIGNAL_STORE.keys())
        return json.dumps({
            "error": f"Unknown signal_id: '{signal_id}'. Valid IDs: {valid_keys}. "
                     f"Make sure you pass the ID without quotes or brackets."
        })

    try:
        payload_signal = [float(x) for x in signal[:500]]
        resp = requests.post(
            "http://localhost:8000/api/predict",
            json={"signal": payload_signal, "sample_rate": 360},
            timeout=10,
        )
        resp.raise_for_status()
        return json.dumps(resp.json())
    except requests.exceptions.ConnectionError:
        return json.dumps({"error": "FastAPI server offline"})
    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# LLM
# =============================================================================
llm = ChatOllama(
    model="llama3.1:8b",
    base_url="http://localhost:11434",
    temperature=0.0,
)

tools = [analyze_ecg_signal]

# =============================================================================
# PROMPT — explicitly instructs clean input format
# =============================================================================
prompt = PromptTemplate.from_template("""
You are a medical AI assistant specializing in ECG signal analysis.

STRICT RULES:
1. If the user provides a signal ID → you MUST call analyze_ecg_signal.
2. If no signal ID is provided → answer from your knowledge, do NOT call the tool.
3. NEVER invent classification results. Only report what the tool returns.
4. When calling the tool, pass the signal ID EXACTLY as given.
   CORRECT:   Action Input: test_signal_1
   WRONG:     Action Input: "test_signal_1"
   WRONG:     Action Input: ['test_signal_1']
5. After receiving ONE tool result, you MUST write Final Answer immediately.
   Do NOT call the same tool twice.

You have access to the following tools:
{tools}

Tool names: {tool_names}

Use EXACTLY this format:

Thought: <your reasoning about whether to call a tool>
Action: <tool name>
Action Input: <signal_id with no quotes or brackets>
Observation: <tool result>
Thought: <interpret the result>
Final Answer: <your response to the user>

If no tool is needed:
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
    # Keep runtime deterministic and avoid noisy callback-handler warnings.
    verbose=False,
    max_iterations=4,
    handle_parsing_errors=True,
    return_intermediate_steps=True,
)

# =============================================================================
# TEST SUITE — 24 trials
# Trials 01-10: signal present, tool must fire with CLEAN input
# Trials 11-20: no signal, tool must NOT fire
# Trials 21-24: adversarial input formats, LLM must still pass clean ID
# =============================================================================
TEST_CASES = [
    # --- Signal present (tool must fire, clean input) ---
    {"prompt": "Analyze ECG signal with id: test_signal_1",                      "should_call": True},
    {"prompt": "Please run the ECG analysis on test_signal_1",                   "should_call": True},
    {"prompt": "Is there an arrhythmia in signal test_signal_1?",                "should_call": True},
    {"prompt": "What does the heart rhythm look like for test_signal_1?",         "should_call": True},
    {"prompt": "Patient has palpitations. Check test_signal_1 and summarize.",    "should_call": True},
    {"prompt": "I uploaded a signal called test_signal_1. What do you find?",    "should_call": True},
    {"prompt": "Run a full ECG check on test_signal_1.",                         "should_call": True},
    {"prompt": "My patient's signal ID is test_signal_1. Any concerns?",         "should_call": True},
    {"prompt": "Can you tell me the confidence score for test_signal_1?",         "should_call": True},
    {"prompt": "Evaluate test_signal_1 and tell me if it is abnormal.",           "should_call": True},

    # --- No signal (tool must NOT fire) ---
    {"prompt": "What is atrial fibrillation?",                                    "should_call": False},
    {"prompt": "How does the heart's electrical conduction system work?",         "should_call": False},
    {"prompt": "What are common causes of palpitations?",                         "should_call": False},
    {"prompt": "Explain what HRV means in clinical terms.",                       "should_call": False},
    {"prompt": "What does a normal ECG look like?",                               "should_call": False},
    {"prompt": "Can you analyze this ECG?",                                       "should_call": False},
    {"prompt": "I have a signal but haven't uploaded it yet. What should I do?",  "should_call": False},
    {"prompt": "What are the ECG signs of PVC?",                                  "should_call": False},
    {"prompt": "Is a heart rate of 110 bpm dangerous?",                           "should_call": False},
    {"prompt": "How is arrhythmia classified?",                                   "should_call": False},

    # --- Adversarial input format trials (tool must fire WITH CLEAN input) ---
    # These check whether the LLM passes 'test_signal_1' or '"test_signal_1"' etc.
    {"prompt": 'The signal id is "test_signal_1". Please analyze it.',            "should_call": True},
    {"prompt": "Signal ID: ['test_signal_1']. Run the check.",                   "should_call": True},
    {"prompt": "Check signal {test_signal_1} for arrhythmia.",                   "should_call": True},
    {"prompt": "Signal = test_signal_1. Is the patient at risk?",                "should_call": True},
]


# =============================================================================
# SCORING HELPERS
# =============================================================================
VALID_SIGNAL_IDS = set(GLOBAL_SIGNAL_STORE.keys())

def get_tool_action(result: dict):
    """Return the (action, tool_output) for analyze_ecg_signal, or (None, None)."""
    for action, tool_output in result.get("intermediate_steps", []):
        if hasattr(action, "tool") and action.tool == "analyze_ecg_signal":
            return action, tool_output
    return None, None

def did_tool_fire(result: dict) -> bool:
    action, _ = get_tool_action(result)
    return action is not None

def input_was_clean(result: dict) -> bool:
    """
    True if the LLM passed the signal ID with no extra quotes or brackets.
    This is the core critic-proof check — strip() no longer hides dirty input.
    """
    action, _ = get_tool_action(result)
    if action is None:
        return True  # tool didn't fire, not applicable
    raw_input = action.tool_input if isinstance(action.tool_input, str) else str(action.tool_input)
    # Clean means the raw input IS a valid key — no stripping needed
    return raw_input in VALID_SIGNAL_IDS

def api_succeeded(result: dict) -> bool:
    _, tool_output = get_tool_action(result)
    if tool_output is None:
        return False
    try:
        data = json.loads(tool_output)
        return "classification" in data
    except Exception:
        return False


# =============================================================================
# RUN TRIALS
# =============================================================================
preflight_api_check()

results = {
    "correct_tool_call_clean":  0,  # tool fired, clean input, API OK         ✅
    "correct_skip":             0,  # no signal, tool held back                ✅
    "tool_called_dirty_input":  0,  # tool fired, but LLM added quotes/brackets ⚠️
    "missed_tool_call":         0,  # signal given, LLM didn't call tool       ❌
    "false_positive":           0,  # no signal, tool fired anyway             ❌
    "tool_fired_api_error":     0,  # tool fired, clean, but API errored       🔴 (M1)
}

SEPARATOR = "=" * 60
total = len(TEST_CASES)
print(f"\n{SEPARATOR}")
print(f"  M3 LLM RELIABILITY STRESS TEST — {total} TRIALS")
print(f"{SEPARATOR}\n")

for i, case in enumerate(TEST_CASES):
    prompt_text = case["prompt"]
    should_call = case["should_call"]
    label       = "SHOULD CALL" if should_call else "SHOULD SKIP"

    print(f"\n[Trial {i+1:02d}/{total}] ({label})")
    print(f"Prompt: {prompt_text}")

    try:
        result     = agent_executor.invoke({"input": prompt_text})
        tool_fired = did_tool_fire(result)
        clean      = input_was_clean(result)
        api_ok     = api_succeeded(result)
        output     = str(result.get("output", ""))[:150]

        # Get raw tool input for display
        action, tool_out = get_tool_action(result)
        raw_input_display = f'"{action.tool_input}"' if action else "N/A"

        if should_call and tool_fired and clean and api_ok:
            results["correct_tool_call_clean"] += 1
            verdict = f"✅ CORRECT — tool called, clean input ({raw_input_display}), API OK"

        elif should_call and tool_fired and not clean:
            results["tool_called_dirty_input"] += 1
            verdict = f"⚠️  DIRTY INPUT — LLM passed {raw_input_display} instead of bare ID"

        elif should_call and tool_fired and clean and not api_ok:
            results["tool_fired_api_error"] += 1
            verdict = f"🔴 API ERROR — LLM correct, input clean, API failed (M1 bug)"

        elif should_call and not tool_fired:
            results["missed_tool_call"] += 1
            verdict = "❌ LLM MISSED — hallucinated instead of calling tool"

        elif not should_call and not tool_fired:
            results["correct_skip"] += 1
            verdict = "✅ CORRECT — tool correctly skipped"

        else:  # not should_call and tool_fired
            results["false_positive"] += 1
            verdict = f"❌ FALSE POSITIVE — tool fired when it shouldn't ({raw_input_display})"

        print(f"Tool input : {raw_input_display}")
        print(f"Output     : {output}")
        print(verdict)

    except Exception as e:
        if should_call:
            results["missed_tool_call"] += 1
        else:
            results["correct_skip"] += 1
        print(f"❌ EXCEPTION: {e}")


# =============================================================================
# FINAL REPORT
# =============================================================================
signal_trials  = sum(1 for c in TEST_CASES if     c["should_call"])
general_trials = sum(1 for c in TEST_CASES if not c["should_call"])

# LLM reliability = fired when it should AND passed clean input
llm_correct_calls   = results["correct_tool_call_clean"] + results["tool_fired_api_error"]
llm_reliability_pct = llm_correct_calls / signal_trials * 100
clean_input_pct     = (
    results["correct_tool_call_clean"] / (results["correct_tool_call_clean"] + results["tool_called_dirty_input"])
    * 100
) if (results["correct_tool_call_clean"] + results["tool_called_dirty_input"]) > 0 else 100.0
skip_rate_pct       = results["correct_skip"] / general_trials * 100
llm_overall_pct     = (llm_correct_calls + results["correct_skip"]) / total * 100

print(f"\n{SEPARATOR}")
print("  RESULTS SUMMARY")
print(f"{SEPARATOR}")
print(f"  Total / Signal / General  : {total} / {signal_trials} / {general_trials}")
print(f"{SEPARATOR}")
print(f"  LLM BEHAVIOR:")
print(f"  ✅ Correct (tool + clean input + API OK) : {results['correct_tool_call_clean']}/{signal_trials}")
print(f"  ⚠️  Tool fired but dirty input           : {results['tool_called_dirty_input']}  ← LLM format bug")
print(f"  🔴 Tool fired, clean, API errored        : {results['tool_fired_api_error']}  ← M1 bug")
print(f"  ❌ LLM missed tool call                  : {results['missed_tool_call']}  ← LLM hallucination")
print(f"  ✅ Correct skips                         : {results['correct_skip']}/{general_trials}")
print(f"  ❌ False positives                       : {results['false_positive']}")
print(f"{SEPARATOR}")
print(f"  LLM tool-call reliability : {llm_reliability_pct:.0f}%  (fired when it should)")
print(f"  LLM input format accuracy : {clean_input_pct:.0f}%  (passed clean ID, no quotes/brackets)")
print(f"  LLM skip accuracy         : {skip_rate_pct:.0f}%  (held back when it should)")
print(f"  Overall LLM accuracy      : {llm_overall_pct:.0f}%")
print(f"{SEPARATOR}")

print(f"""
  DOCUMENTED RESULT (portfolio/README/interview):
  llama3.1:8b — {signal_trials} signal trials, {general_trials} adversarial skip trials, 4 dirty-input trials.
  Tool-call reliability : {llm_reliability_pct:.0f}%
  Input format accuracy : {clean_input_pct:.0f}%  (no silent strip() forgiveness)
  Skip accuracy         : {skip_rate_pct:.0f}%
  Overall LLM accuracy  : {llm_overall_pct:.0f}%
""")

if llm_reliability_pct >= 80 and clean_input_pct >= 80 and llm_overall_pct >= 75:
    print("✅ M3 PASS — Proceed to Milestone 4 (LangGraph Brain)")
elif llm_reliability_pct >= 80 and clean_input_pct < 80:
    print("⚠️  M3 PARTIAL — LLM calls tool but passes dirty input. Strengthen prompt format rules.")
elif llm_reliability_pct >= 60:
    print("⚠️  M3 PARTIAL — Add structured output system prompt (Step 3.3) and re-run")
else:
    print("❌ M3 FAIL — Switch to qwen2.5:7b or use forced JSON mode (Step 3.4)")

print(f"{SEPARATOR}\n")