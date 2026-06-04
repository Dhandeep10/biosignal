from typing import List, Optional, TypedDict


class AgentState(TypedDict):
   signal_data: List[float]
   sample_rate: int
   patient_context: str

   prediction: dict
   hrv_metrics: dict

   rag_query: str
   rag_chunks: List[dict]

   final_report: str

   error: Optional[str]
   node_log: List[str]