import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from utils.state import EmailClassification
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import json
import re
project_root = Path(__file__).parent.parent
env_path = project_root / '.env'
load_dotenv(dotenv_path=env_path)

print("\n" + "="*70)
print("🤖 INITIALIZING LOCAL MODEL")
print("="*70)

MODEL_PATH = "models"

print(f"\n📂 Loading model from: {MODEL_PATH}")
print("   This may take a minute on first load...")

llm = None
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True
    )
    
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=200,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        return_full_text=False
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    
    print("✅ Local model loaded successfully!")
    print(f"   Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    
except Exception as e:
    print(f"❌ Error loading local model: {e}")
    exit(1)

from langchain.prompts import PromptTemplate

from langchain.prompts import PromptTemplate

CLASSIFICATION_PROMPT = PromptTemplate(
    input_variables=["email_body"],
    template="""<start_of_turn>user
You are an intelligent email classifier. Your task is to analyze the given email and return a structured JSON classification.

Follow these strict rules:
1. Output ONLY a valid JSON object — no comments, explanations, or extra text.
2. Use these exact keys:
   - "category": One of the predefined categories listed below.
   - "urgency": Integer between 1 and 10 (see urgency scale).
   - "confidence": Floating-point number between 0.0 and 1.0 (see confidence scale).

------------------------------------------------------------
📁 CATEGORY DEFINITIONS
------------------------------------------------------------
- "Sales Inquiry" → Questions about pricing, subscription plans, discounts, or purchases.
- "General Inquiry" → General questions or requests for information not tied to sales or support.
- "Technical Issue" → Reports of bugs, login problems, account errors, or performance issues.
- "Customer Support" → Help with existing services, billing, refunds, or assistance requests.
- "Urgent" → Messages that demand immediate action (contain words like “urgent”, “ASAP”, “immediately”).
- "Personal" → Friendly or thank-you notes without business context.
- "Other" → Messages that don’t fit any above category.

------------------------------------------------------------
📊 URGENCY SCALE
------------------------------------------------------------
1–2 → Very Low: Casual or non-business messages.
3–4 → Low: General inquiries or routine communication.
5–6 → Medium: Normal business inquiries requiring response soon.
7–8 → High: Time-sensitive issues or potential customer impact.
9–10 → Critical/Urgent: Requires immediate attention.

------------------------------------------------------------
🎯 CONFIDENCE SCALE
------------------------------------------------------------
0.80–1.00 → Very High Confidence (clear intent)
0.60–0.79 → Moderate Confidence (some ambiguity)
0.40–0.59 → Low Confidence (unclear intent)
0.00–0.39 → Very Low Confidence (vague or incomplete)

------------------------------------------------------------
💡 EXAMPLES
------------------------------------------------------------

Email: "What's your Pro plan pricing? We need quotes ASAP."
Output: {{"category": "Sales Inquiry", "urgency": 7, "confidence": 0.92}}

Email: "Can you explain the difference between your plans?"
Output: {{"category": "General Inquiry", "urgency": 4, "confidence": 0.85}}

Email: "URGENT! My account is completely locked out!"
Output: {{"category": "Technical Issue", "urgency": 10, "confidence": 0.95}}

Email: "Thanks so much for your help yesterday!"
Output: {{"category": "Personal", "urgency": 2, "confidence": 0.88}}

Email: "I’d like to request a refund for my last payment."
Output: {{"category": "Customer Support", "urgency": 6, "confidence": 0.90}}

------------------------------------------------------------
Now classify the following email and respond with ONLY the JSON object:

Email: {email_body}
Output:<end_of_turn>
<start_of_turn>model
"""
)

DRAFTING_PROMPT = PromptTemplate(
    input_variables=["email_body", "context_data"],
    template="""<start_of_turn>user
You are a professional customer service email writer.
Read the customer's email carefully and craft a clear, polite, and well-formatted reply using the provided company context.

Follow these rules strictly:
- Start with an appropriate greeting (e.g., "Hi [Name]," or "Dear Customer,").
- Maintain a warm, empathetic, and professional tone throughout.
- Present key details in bullet points or short paragraphs for readability.
- End with a friendly closing line and a professional sign-off.
- Do not include placeholders like [Your Name] — use a realistic signature format.

Customer’s Email:
{email_body}

Company Context:
{context_data}

Write ONLY the complete email body below, properly formatted with line breaks and spacing for readability.
<end_of_turn>
<start_of_turn>model
Dear Customer,

"""
)
