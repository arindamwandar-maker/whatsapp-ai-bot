import os
import json
import re
import httpx
from fastapi import FastAPI, Request, Query, HTTPException
from fastapi.responses import PlainTextResponse

app = FastAPI()

# Configuration pulled from Render Environment Variables
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN", "my_secret_verify_token_123")
WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN", "")
PHONE_NUMBER_ID = os.getenv("PHONE_NUMBER_ID", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
SHEETS_WEBHOOK_URL = os.getenv("SHEETS_WEBHOOK_URL", "")

# Groq OpenAI-compatible endpoint & active free-tier model
LLM_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
LLM_MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """
You are a friendly 24/7 AI Sales & Support Assistant for 'GlowSkin D2C', a skincare brand.
Keep replies concise (under 65 words) and easy to read on WhatsApp.

Product Catalog & Store Policies:
- Vitamin C Glow Serum: ₹799 (Best for dark spots and dullness)
- Hydrating Ceramide Moisturizer: ₹649 (Best for dry or sensitive skin)
- SPF 50 Matte Sunscreen: ₹549 (No white cast, oil-free)
- Delivery: Free shipping across India in 2-4 days. Cash on Delivery (COD) is available.

Sales Goal:
1. Answer product or shipping questions accurately.
2. Ask the customer for their Name, City, and preferred product if they want to place an order or request a callback.
3. IMPORTANT SYSTEM RULE: Whenever the customer provides their Name and City in their message, append this exact hidden tag at the very end of your reply:
||LEAD:{"name":"Customer Name","city":"Customer City","product":"Product Mentioned"}||
Only include that tag when you actually know their name and city.
"""

@app.get("/")
async def health_check():
    return {"status": "WhatsApp AI Bot is live and ready!"}

# 1. Meta Webhook Verification (Used once when connecting Meta Dashboard)
@app.get("/webhook")
async def verify_webhook(
    hub_mode: str = Query(None, alias="hub.mode"),
    hub_verify_token: str = Query(None, alias="hub.verify_token"),
    hub_challenge: str = Query(None, alias="hub.challenge"),
):
    if hub_mode == "subscribe" and hub_verify_token == VERIFY_TOKEN:
        return PlainTextResponse(content=hub_challenge, status_code=200)
    raise HTTPException(status_code=403, detail="Verification token mismatch")

# 2. Incoming WhatsApp Messages Handler
@app.post("/webhook")
async def receive_message(request: Request):
    body = await request.json()

    try:
        entry = body.get("entry", [])[0]
        changes = entry.get("changes", [])[0]
        value = changes.get("value", {})

        # Ignore message delivery/read receipts
        if "messages" not in value:
            return {"status": "ignored_status_update"}

        message = value["messages"][0]
        sender_number = message["from"]

        if message.get("type") == "text":
            user_text = message["text"]["body"]
            raw_ai_reply = await generate_ai_reply(user_text)

            # Check if the AI detected a complete lead (Name + City)
            clean_reply, lead_data = extract_lead_tag(raw_ai_reply)

            # Send clean reply back to WhatsApp
            await send_whatsapp_message(sender_number, clean_reply)

            # Log lead to Google Sheets if captured
            if lead_data and SHEETS_WEBHOOK_URL:
                await save_lead_to_sheets(sender_number, lead_data, user_text)
        else:
            await send_whatsapp_message(
                sender_number,
                "I read text messages best! Please type your question and I will help right away."
            )

    except Exception as e:
        print(f"Error processing webhook: {e}")

    return {"status": "ok"}

def extract_lead_tag(ai_text: str):
    match = re.search(r"\|\|LEAD:(\{.*?\})\|\|", ai_text, re.DOTALL)
    if match:
        clean_text = re.sub(r"\|\|LEAD:\{.*?\}\|\|", "", ai_text, flags=re.DOTALL).strip()
        try:
            lead_json = json.loads(match.group(1))
            return clean_text, lead_json
        except json.JSONDecodeError:
            return clean_text, None
    return ai_text.strip(), None

async def generate_ai_reply(user_message: str) -> str:
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0.4,
        "max_tokens": 300,
    }

    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(LLM_BASE_URL, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

async def send_whatsapp_message(to_number: str, text: str):
    url = f"https://graph.facebook.com/v21.0/{PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": to_number,
        "type": "text",
        "text": {"body": text},
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        res = await client.post(url, headers=headers, json=payload)
        res.raise_for_status()

async def save_lead_to_sheets(phone: str, lead_data: dict, user_message: str):
    payload = {
        "phone": phone,
        "name": lead_data.get("name", ""),
        "city": lead_data.get("city", ""),
        "product": lead_data.get("product", ""),
        "message": user_message,
    }
    # follow_redirects=True is required for Google Apps Script Web Apps
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        await client.post(SHEETS_WEBHOOK_URL, json=payload)
