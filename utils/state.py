from typing import TypedDict, Optional, Annotated, Sequence
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

class EmailClassification(BaseModel):
    category: str = Field(description="One of: Urgent, Sales Inquiry, General Question, Personal, Spam.")
    urgency_score: int = Field(description="A score from 1 (Low) to 10 (Critical) for urgency.")
    confidence_score: float = Field(description="LLM's confidence in its classification (0.0 to 1.0).")

class EmailState(TypedDict):

    email_id: str
    email_body: str
    email_sender: str
    
    classification: Optional[EmailClassification]
    draft_reply: Optional[str]  
    context_data: Optional[str] 
     
    user_feedback: Optional[str]
    
    messages: Annotated[Sequence[BaseMessage], add_messages]