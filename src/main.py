import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import uuid
from langchain_core.messages import HumanMessage
from utils.state import EmailState 
from src.graph import agent_app, drafting_agent_node
from utils.tools import send_email_reply

print("\n" + "="*70)
print("🤖 AI EMAIL AGENT - LANGGRAPH WORKFLOW")
print("="*70)
print("\n⚠️  RAG CHECK: Ensure utils/rag_builder.py has been run once")
print("    This creates the FAISS index for knowledge retrieval\n")

print("="*70)
print("📧 EMAIL INPUT")
print("="*70)

print("\n" + "-"*70)
email_sender = input("📨 Enter sender email: ").strip()
print("\n📝 Enter email body (press Enter twice when done):")
print("-" * 70)

lines = []
while True:
    line = input()
    if line == "":
        if lines and lines[-1] == "":
            break
        lines.append(line)
    else:
        lines.append(line)

email_body = "\n".join(lines[:-1])

email_data = {
    "email_id": str(uuid.uuid4()),
    "email_sender": email_sender,
    "email_body": email_body,
}

print("\n" + "="*70)
print("✅ EMAIL LOADED SUCCESSFULLY")
print("="*70)
print(f"📬 From: {email_data['email_sender']}")
print(f"📧 Email ID: {email_data['email_id']}")
print(f"📄 Body Preview: {email_data['email_body'][:100]}{'...' if len(email_data['email_body']) > 100 else ''}")
print("="*70)

print("\n" + "="*70)
print("🔧 INITIALIZING AGENT STATE")
print("="*70)

initial_state = EmailState(
    email_id=email_data["email_id"],
    email_body=email_data["email_body"],
    email_sender=email_data["email_sender"],
    classification=None,
    draft_reply=None,
    context_data=None,
    user_feedback=None,
    messages=[HumanMessage(content=email_data["email_body"])]
)

print("✅ Initial state created")
print(f"   - Email ID: {initial_state['email_id']}")
print(f"   - Sender: {initial_state['email_sender']}")

config = {"configurable": {"thread_id": email_data["email_id"]}}
print(f"✅ Configuration set with thread_id: {email_data['email_id'][:8]}...")

print("\n" + "="*70)
print("🚀 STARTING LANGGRAPH WORKFLOW")
print("="*70)
print("\nWorkflow Steps:")
print("  1️⃣  Read Email")
print("  2️⃣  Classify Email (AI)")
print("  3️⃣  RAG Lookup (if needed)")
print("  4️⃣  Draft Reply (AI)")
print("  5️⃣  Human Review (HITL)")
print("  6️⃣  Send Email\n")

step_count = 0
final_state = {}

for s in agent_app.stream(initial_state, config=config, stream_mode="values"):
    step_count += 1
    
    print("\n" + "-"*70)
    print(f"📍 STEP {step_count} UPDATE")
    print("-"*70)
    
    if s.get('classification') and s.get('classification') != final_state.get('classification'):
        print(f"✅ Classification Updated:")
        print(f"   - Category: {s['classification'].category}")
        print(f"   - Urgency: {s['classification'].urgency_score}/10")
        print(f"   - Confidence: {s['classification'].confidence_score:.2%}")
    
    if s.get('context_data') and s.get('context_data') != final_state.get('context_data'):
        print(f"✅ RAG Context Retrieved:")
        preview = s['context_data'][:200].replace('\n', ' ')
        print(f"   - Preview: {preview}...")
    
    if s.get('draft_reply') and s.get('draft_reply') != final_state.get('draft_reply'):
        print(f"✅ Draft Reply Generated:")
        preview = s['draft_reply'][:150].replace('\n', ' ')
        print(f"   - Preview: {preview}...")
    
    final_state = s

print("\n" + "="*70)
print("⏸️  WORKFLOW PAUSED FOR HUMAN REVIEW")
print("="*70)

print("\n" + "="*70)
print("👤 HUMAN-IN-THE-LOOP (HITL) INTERVENTION")
print("="*70)

print(f"\n📊 CLASSIFICATION RESULTS:")
if final_state.get('classification'):
    print(f"   Category: {final_state['classification'].category}")
    print(f"   Urgency: {final_state['classification'].urgency_score}/10")
    print(f"   Confidence: {final_state['classification'].confidence_score:.2%}")

print(f"\n📚 RAG CONTEXT USED:")
print("-"*70)
if final_state.get('context_data'):
    context = final_state['context_data']
    print(context[:400] + "..." if len(context) > 400 else context)
else:
    print("No external context retrieved")
print("-"*70)

print(f"\n📝 GENERATED DRAFT REPLY:")
print("="*70)
print(final_state.get('draft_reply', 'No draft found.'))
print("="*70)

print(f"\n✏️  REVIEW OPTIONS:")
print(f"   1. Type 'APPROVE' to send the email as-is")
print(f"   2. Type 'REJECT' followed by your feedback to request revisions")
print(f"   Example: REJECT. Make it more casual and mention discounts first\n")

feedback = input("👉 Your feedback: ").strip()

final_state['user_feedback'] = feedback

print("\n" + "="*70)
if feedback.upper().startswith("APPROVE"):
    print("✅ APPROVED - Proceeding to send email...")
    print("="*70)
    
    result = send_email_reply.invoke({
        "recipient": final_state["email_sender"],
        "subject": "Re: Your Inquiry",
        "body": final_state["draft_reply"]
    })
    
    print(f"\n✅ {result}")
    print("\n" + "="*70)
    print("🎉 WORKFLOW COMPLETE - Email Sent!")
    print("="*70)
    
else:
    print("🔄 REJECTED - Requesting AI to revise draft...")
    print(f"📝 Feedback provided: {feedback}")
    print("="*70)
    
    print("\n🔄 RE-DRAFTING WITH YOUR FEEDBACK...")
    
    revised_state = drafting_agent_node(final_state)
    final_state.update(revised_state)
    
    print("\n" + "="*70)
    print("👤 REVIEW REVISED DRAFT")
    print("="*70)
    print(f"\n📝 REVISED DRAFT REPLY:")
    print("="*70)
    print(final_state.get('draft_reply', 'No draft found.'))
    print("="*70)
    
    final_approval = input("\n👉 Type 'APPROVE' to send or provide more feedback: ").strip()
    
    print("\n" + "="*70)
    if final_approval.upper().startswith("APPROVE"):
        print("✅ APPROVED - Proceeding to send email...")
        print("="*70)
        
        result = send_email_reply.invoke({
            "recipient": final_state["email_sender"],
            "subject": "Re: Your Inquiry",
            "body": final_state["draft_reply"]
        })
        
        print(f"\n✅ {result}")
        print("\n" + "="*70)
        print("🎉 WORKFLOW COMPLETE - Email Sent!")
        print("="*70)
    else:
        print("🔄 Additional feedback received")
        print(f"📝 You can re-run the workflow to continue refining")
        print("="*70)

print("\n" + "="*70)
print("✅ WORKFLOW COMPLETE")
print("="*70)
print(f"\n📊 FINAL STATE SUMMARY:")
print(f"   Email ID: {final_state.get('email_id', 'N/A')}")
print(f"   Sender: {final_state.get('email_sender', 'N/A')}")
print(f"   Classification: {final_state.get('classification').category if final_state.get('classification') else 'N/A'}")
print(f"   Draft Generated: {'Yes' if final_state.get('draft_reply') else 'No'}")
print(f"   RAG Used: {'Yes' if final_state.get('context_data') else 'No'}")
print(f"   User Action: {final_state.get('user_feedback', 'No action')}")

print("\n" + "="*70)
print("🎉 EMAIL AGENT SESSION ENDED")
print("="*70 + "\n")