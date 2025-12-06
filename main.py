import os
import json
import uvicorn
import httpx
from typing import List, Literal, Optional
import fastapi
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from dotenv import load_dotenv
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from collections import defaultdict

load_dotenv()

# --- Rate Limiting & Metering Setup ---
limiter = Limiter(key_func=get_remote_address)
USAGE_DB = defaultdict(int)  # In-memory usage meter: {user_id: count}

# --- Pydantic Models ---

class FeatureUsage(BaseModel):
    feature_a: int = 0
    feature_b: int = 0
    feature_c: int = 0

class UsageStats(BaseModel):
    last_seen_at: str
    login_days_last_30: int
    feature_usage: FeatureUsage

class SupportMessage(BaseModel):
    timestamp: str
    text: str

class Profile(BaseModel):
    plan: str
    signup_date: str
    country: str
    mrr: float

class ChurnRequest(BaseModel):
    user_id: str
    profile: Profile
    usage_stats: UsageStats
    support_messages: List[SupportMessage]

class ChurnResponse(BaseModel):
    user_id: str
    churn_risk_score: int = Field(..., ge=0, le=100)
    risk_level: Literal["low", "medium", "high"]
    reasons: List[str]
    recommended_actions: List[str]


# --- Logic ---

API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "amazon/nova-2-lite-v1:free"

async def analyze_churn(payload: dict) -> dict:
    """
    Constructs the prompt, calls OpenRouter, and parses the response.
    """
    if not API_KEY:
        raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY not set.")

    # 1. Build Prompts
    system_prompt = (
        "You are an elite Customer Success AI & Data Scientist for a SaaS company.\n"
        "Your goal is to prevent churn by identifying subtle risk signals in user data.\n"
        "Analyze the provided user profile, usage metrics, and support history deeply.\n"
        "Look for:\n"
        "1. Value Gaps: Is the user paying for a plan they aren't utilizing?\n"
        "2. Engagement Drop-offs: distinct reductions in login frequency or key feature usage.\n"
        "3. Sentiment Flags: Frustration, pricing complaints, or bug reports in support messages.\n"
        "4. Competitor threats or explicit mentions of cancellation.\n"
        "\n"
        "You must respond with STRICT JSON only. No preamble, no postscript."
    )

    # Summarize sub-components for the user prompt
    profile = payload.get("profile", {})
    usage = payload.get("usage_stats", {})
    messages = payload.get("support_messages", [])

    user_prompt = f"""
    ### TARGET USER ANALYSIS
    
    #### A. ACCOUNT PROFILE
    - **User ID**: {payload.get('user_id', 'Unknown')}
    - **Current Plan**: {profile.get('plan')} (Check if this matches their usage level)
    - **Monthly Recurring Revenue (MRR)**: ${profile.get('mrr')}
    - **Geography**: {profile.get('country')}
    - **Tenure**: Member since {profile.get('signup_date')}

    #### B. USAGE TELEMETRY (Last 30 Days)
    - **Last Active**: {usage.get('last_seen_at')}
    - **Login Frequency**: {usage.get('login_days_last_30')} days / 30
    - **Feature ADOPTION**:
      {json.dumps(usage.get('feature_usage', {}), indent=2)}

    #### C. SENTIMENT & SUPPORT HISTORY
    (Chronological Order - Pay attention to tone progression)
    """
    
    if not messages:
        user_prompt += "\n    - No support tickets found (Neutral signal)."
    else:
        for msg in messages:
            user_prompt += f"\n    - [{msg.get('timestamp')}] : \"{msg.get('text')}\""

    user_prompt += """

    ### OUTPUT REQUIREMENTS
    Based on the above, generate a JSON object with:

    1. **churn_risk_score** (0-100):
       - 0-39: Safe. User is healthy.
       - 40-69: At Risk. Showing signs of skepticism or reduced usage.
       - 70-100: CRITICAL. Churn likely imminent without intervention.

    2. **risk_level**: "low", "medium", or "high".

    3. **reasons** (List[str]):
       - Be specific. Don't say "Low usage". Say "Login frequency (2/30 days) is critically low for a Pro plan user."
       - Cite specific features or support quotes.
       - Identify root causes (e.g., "Technical debt causing frustration" vs "Price sensitivity").

    4. **recommended_actions** (List[str]):
       - Propose 3-4 concrete, high-impact retention strategies.
       - tailored to the specific risk factors (e.g., "Schedule technical onboarding" vs "Offer 20% loyalty discount").

    ### JSON RESPONSE FORMAT:
    {
      "churn_risk_score": <int>,
      "risk_level": "<string>",
      "reasons": ["<string>", ...],
      "recommended_actions": ["<string>", ...]
    }
    """

    # 2. Call OpenRouter
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "HTTP-Referer": "http://localhost",
        "X-Title": "ChurnPredictor",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.1
    }

    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(OPENROUTER_URL, headers=headers, json=data, timeout=30.0)
            resp.raise_for_status()
            result_json = resp.json()
        except httpx.HTTPError as e:
            raise HTTPException(status_code=500, detail=f"OpenRouter API error: {str(e)}")

    # 3. Parse Response
    try:
        content_str = result_json["choices"][0]["message"]["content"]
        # Attempt to clean markdown code blocks if present (common LLM behavior)
        if content_str.strip().startswith("```json"):
            content_str = content_str.strip().split("\n", 1)[1]
            if content_str.strip().endswith("```"):
                content_str = content_str.strip()[:-3]
        
        parsed = json.loads(content_str)
    except (KeyError, json.JSONDecodeError, IndexError) as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse model response: {str(e)}")

    # 4. Enforce Risk Level Mapping if missing
    score = parsed.get("churn_risk_score", 0)
    risk_level = parsed.get("risk_level")

    if not risk_level:
        if score < 40:
            parsed["risk_level"] = "low"
        elif score < 70:
            parsed["risk_level"] = "medium"
        else:
            parsed["risk_level"] = "high"
            
    # Ensure all required fields are present with defaults if necessary to avoid validation error
    # (Though Pydantic will catch this next, we want to be robust)
    parsed.setdefault("churn_risk_score", score)
    parsed.setdefault("reasons", [])
    parsed.setdefault("recommended_actions", [])
    
    return parsed


# --- FastAPI App ---

app = FastAPI(title="ChurnPredictor")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.get("/usage/{user_id}")
async def get_usage(user_id: str):
    """Check how many times a user has called the API (In-Memory)."""
    return {"user_id": user_id, "usage_count": USAGE_DB[user_id]}

@app.post("/predict_churn", response_model=ChurnResponse)
@limiter.limit("10/minute")
async def predict_churn(request: fastapi.Request, payload: ChurnRequest):
    # Convert Pydantic model to dict
    data_dict = payload.model_dump()
    
    # Metering
    USAGE_DB[payload.user_id] += 1
    
    analysis_result = await analyze_churn(data_dict)
    
    # Merge result with user_id for the final response
    return {
        "user_id": payload.user_id,
        **analysis_result
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
