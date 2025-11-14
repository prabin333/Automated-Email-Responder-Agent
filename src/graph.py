from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage
from utils.state import EmailState, EmailClassification
from models.llm_config import llm, CLASSIFICATION_PROMPT, DRAFTING_PROMPT
from utils.tools import knowledge_base_lookup, send_email_reply
import json
import re

print("\n" + "="*70)
print("🔧 INITIALIZING LANGGRAPH WORKFLOW")
print("="*70)

print("\n📍 Using local model (no tool binding)")
agent_llm = llm
print("✅ LLM ready for inference\n")

def read_email_node(state: EmailState) -> EmailState:
    """Placeholder for a system that ingests a new email."""
    print(f"\n{'='*70}")
    print(f"📧 NODE: READ EMAIL")
    print(f"{'='*70}")
    print(f"   Sender: {state['email_sender']}")
    print(f"   Email ID: {state['email_id'][:8]}...")
    print(f"   Body length: {len(state['email_body'])} characters")
    return state

def classify_email_node(state: EmailState) -> EmailState:
    """Classifies the email - extracts JSON from LLM."""
    print(f"\n{'='*70}")
    print(f"🔍 NODE: CLASSIFY EMAIL")
    print(f"{'='*70}")
    print(f"   Requesting JSON from LLM...")
    
    try:
        prompt = CLASSIFICATION_PROMPT.format(email_body=state["email_body"])
        response = llm.invoke(prompt)
        
        print(f"   📄 Raw LLM output:\n{response}")
        
        json_match = re.search(r'\{[^}]+\}', response)
        
        if json_match:
            json_str = json_match.group(0)
            print(f"   🔍 Extracted JSON: {json_str}")
            
            data = json.loads(json_str)
            
            category = data.get("category", "General Question")
            urgency = int(data.get("urgency", 5))
            confidence = float(data.get("confidence", 0.5))
            
            urgency = max(1, min(10, urgency))
            confidence = max(0.0, min(1.0, confidence))
            
        else:
            print(f"   ⚠️  No JSON found in response, using defaults")
            category = "General Question"
            urgency = 5
            confidence = 0.5
        
        classification = EmailClassification(
            category=category,
            urgency_score=urgency,
            confidence_score=confidence
        )
        
        print(f"\n   ✅ Classification (from LLM JSON):")
        print(f"      Category: {classification.category}")
        print(f"      Urgency: {classification.urgency_score}/10")
        print(f"      Confidence: {classification.confidence_score:.2%}")
        
        return {"classification": classification}
        
    except Exception as e:
        print(f"\n   ❌ Error: {e}")
        print(f"   📝 Using fallback defaults")
        return {"classification": EmailClassification(
            category="General Question",
            urgency_score=5,
            confidence_score=0.5
        )}

def tool_lookup_node(state: EmailState) -> EmailState:
    """Invokes the RAG tool to fetch context data."""
    print(f"\n{'='*70}")
    print(f"📚 NODE: RAG LOOKUP")
    print(f"{'='*70}")
    
    query = f"{state['classification'].category} query for: {state['email_body'][:50]}..."
    print(f"   Query: {query}")
    print(f"   ⏳ Searching knowledge base...")
    
    context = knowledge_base_lookup.invoke({"query": query})
    
    context_preview = context[:100].replace('\n', ' ')
    print(f"\n   ✅ Context retrieved ({len(context)} chars)")
    print(f"      Preview: {context_preview}...")
    
    return {"context_data": context}

def drafting_agent_node(state: EmailState) -> EmailState:
    """Draft reply - LLM generates email."""
    print(f"\n{'='*70}")
    print(f"📝 NODE: DRAFT REPLY")
    print(f"{'='*70}")

    print(f"   Classification: {state['classification'].category if state['classification'] else 'None'}")
    print(f"   Has RAG Context: {'Yes' if state['context_data'] else 'No'}")
    print(f"   ⏳ Generating email...")
    
    context = state.get("context_data") or "General company information available."
    
    prompt = DRAFTING_PROMPT.format(
        email_body=state["email_body"],
        context_data=context
    )
    
    response = llm.invoke(prompt)
    
    print(f"   📄 LLM output (first 200 chars):\n{response[:200]}...")
    
    draft = response.strip()
    
    if not draft.startswith("Dear"):
        draft = "Dear Customer,\n\n" + draft
    
    if not any(end in draft for end in ["Best regards", "Sincerely", "Regards"]):
        draft = draft + "\n\nBest regards"
    
    print(f"\n   ✅ Draft ready ({len(draft)} chars)")
    
    return {"draft_reply": draft, "messages": [HumanMessage(content=draft)]}

def human_review_node(state: EmailState) -> EmailState:
    """Passthrough node for human review."""
    print(f"\n{'='*70}")
    print(f"⏸️  NODE: HUMAN REVIEW (INTERRUPT)")
    print(f"{'='*70}")
    print(f"   Workflow paused for human review")
    return state

def send_email_node(state: EmailState) -> EmailState:
    """Sends the final email."""
    print(f"\n{'='*70}")
    print(f"📤 NODE: SEND EMAIL")
    print(f"{'='*70}")
    
    result = send_email_reply.invoke({
        "recipient": state["email_sender"],
        "subject": "Re: Your Inquiry",
        "body": state["draft_reply"]
    })
    
    print(f"   ✅ {result}")
    
    return state

def route_after_classification(state: EmailState) -> str:
    """Routes based on LLM's classification."""
    print(f"\n🔀 ROUTING: After Classification")
    
    classification = state["classification"]
    if classification is None:
        print(f"   → Route: DRAFT")
        return "draft"

    category = classification.category.lower()
    
    if "spam" in category:
        print(f"   → Route: END (Spam)")
        return "end"
    
    if "sales" in category or "general" in category or "question" in category:
        print(f"   → Route: RAG LOOKUP")
        return "tool_lookup"
    
    print(f"   → Route: DRAFT")
    return "draft"
    
def route_to_hitl(state: EmailState) -> str:
    """Decides if human review needed based on LLM's urgency/confidence."""
    print(f"\n🔀 ROUTING: To HITL Check")
    
    classification = state["classification"]
    
    if classification.urgency_score >= 8 or classification.confidence_score < 0.7:
        print(f"   → Route: HUMAN_REVIEW (LLM rated high urgency/low confidence)")
        print(f"      Urgency: {classification.urgency_score}/10")
        print(f"      Confidence: {classification.confidence_score:.2%}")
        return "human_review"
    
    if state["draft_reply"] and state["user_feedback"] is None:
        print(f"   → Route: HUMAN_REVIEW (awaiting approval)")
        return "human_review"
    
    if state["user_feedback"] and "approve" in state["user_feedback"].lower():
        print(f"   → Route: SEND (user approved)")
        return "send"
        
    print(f"   → Route: END")
    return "end"

def route_after_hitl(state: EmailState) -> str:
    """Routes after human review."""
    print(f"\n🔀 ROUTING: After HITL")
    
    feedback = state["user_feedback"]
    
    if feedback and "reject" in feedback.lower():
        print(f"   → Route: DRAFT (user rejected)")
        return "draft"
        
    print(f"   → Route: SEND (user approved)")
    return "send"

def build_email_agent_graph():
    print(f"\n📍 Building workflow graph...")
    workflow = StateGraph(EmailState)
    
    print(f"   Adding nodes...")
    workflow.add_node("read", read_email_node)
    workflow.add_node("classify", classify_email_node)
    workflow.add_node("tool_lookup", tool_lookup_node)
    workflow.add_node("draft", drafting_agent_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("send", send_email_node)
    print(f"   ✅ 6 nodes added")
    
    print(f"   Setting entry point...")
    workflow.set_entry_point("read")
    
    print(f"   Adding edges...")
    workflow.add_edge("read", "classify")
    
    workflow.add_conditional_edges(
        "classify",
        route_after_classification,
        {
            "tool_lookup": "tool_lookup",
            "draft": "draft",
            "end": END
        }
    )
    
    workflow.add_edge("tool_lookup", "draft")
    
    workflow.add_conditional_edges(
        "draft",
        route_to_hitl,
        {
            "human_review": "human_review",
            "send": "send",
            "end": END
        }
    )
    
    workflow.add_conditional_edges(
        "human_review",
        route_after_hitl,
        {
            "draft": "draft",
            "send": "send"
        }
    )
    
    workflow.add_edge("send", END)
    print(f"   ✅ All edges configured")
    
    print(f"   Compiling with checkpointer...")
    app = workflow.compile(
        checkpointer=MemorySaver(),
        interrupt_before=["human_review"]
    )
    print(f"   ✅ Workflow compiled")
    
    return app

print(f"\n📍 Initializing agent application...")
agent_app = build_email_agent_graph()
print(f"✅ Agent application ready")
print("="*70 + "\n")