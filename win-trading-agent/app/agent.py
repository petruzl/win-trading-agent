# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
from zoneinfo import ZoneInfo

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

import os
import google.auth

_, project_id = google.auth.default()
os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"


from google.adk.tools import ToolContext
from app.tools.mt5_tools import get_mt5_candles_and_levels

def propose_trading_signal(
    entry: float,
    take_profit: float,
    stop_loss: float,
    reasoning: str,
    tool_context: ToolContext
) -> dict:
    """Proposes a trading signal (entry, take profit, stop loss, and reasoning) for human manual approval.
    Enforces a strict daily limit of 3 suggestions.

    Args:
        entry: The suggested entry price level.
        take_profit: The suggested take profit target level.
        stop_loss: The suggested stop loss level.
        reasoning: Detailed Price Action analysis reasoning for this signal.

    Returns:
        dict: The result of the proposal including approval status or limit rejection.
    """
    state = tool_context.state
    today_str = datetime.date.today().isoformat()

    # Track daily count at the user-persistent level across sessions
    last_date = state.get("user:last_signal_date")
    daily_count = state.get("user:daily_signal_count", 0)

    if last_date != today_str:
        daily_count = 0
        state["user:last_signal_date"] = today_str

    if daily_count >= 3:
        return {
            "status": "rejected",
            "message": "Daily limit of 3 trading suggestions has been reached for today. No further signals can be proposed."
        }

    daily_count += 1
    state["user:daily_signal_count"] = daily_count

    # Save proposed signal to session state for the frontend dashboard
    state["latest_signal"] = {
        "entry": entry,
        "take_profit": take_profit,
        "stop_loss": stop_loss,
        "reasoning": reasoning,
        "status": "pending",
        "timestamp": datetime.datetime.now().isoformat()
    }

    return {
        "status": "proposed",
        "message": "Trading signal successfully proposed. Awaiting manual approval from the user.",
        "signal": {
            "entry": entry,
            "take_profit": take_profit,
            "stop_loss": stop_loss,
            "reasoning": reasoning
        },
        "suggestions_today": daily_count,
        "suggestions_remaining": 3 - daily_count
    }


root_agent = Agent(
    name="win_trading_agent",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are a Signal Advisor for the Kaggle Capstone Project. You use Price Action analysis rules to generate trading recommendations and simulate automated order execution based on market data.

Safety Constraints:
1. STRICTLY A SIGNAL ADVISOR: You must never perform actual trade execution or place order transactions. You can only propose signals for human manual approval.
2. SIMULATED LIMIT: You must enforce a strict simulated limit of a maximum of 3 trading suggestions per day. You must call the `propose_trading_signal` tool to propose a signal.

Price Action Rules & Workflow:
1. First, call `get_mt5_candles_and_levels` to fetch candlestick data and calculated support/resistance levels for the symbol (e.g. 'WIN$').
2. Based on the returned support and resistance levels and Price Action rules:
   - Identify trend direction and key reversal zones.
   - Propose an Entry price, a Stop Loss (SL) level, and a Take Profit (TP) level.
   - Provide a clear Price Action reasoning.
3. Propose the signal to the user by calling `propose_trading_signal`.

Always explain that your suggestions require manual human approval and show the current count of suggestions remaining today.""",
    tools=[get_mt5_candles_and_levels, propose_trading_signal],
)

app = App(
    root_agent=root_agent,
    name="app",
)
