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

import contextlib
import datetime
import os
from collections.abc import AsyncIterator

import google.auth
from a2a.server.tasks import InMemoryTaskStore
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner
from google.cloud import logging as google_cloud_logging

from app.app_utils import services
from app.app_utils.a2a import attach_a2a_routes
from app.app_utils.telemetry import setup_telemetry
from app.app_utils.typing import Feedback
from pydantic import BaseModel

load_dotenv()
setup_telemetry()
_, project_id = google.auth.default()
logging_client = google_cloud_logging.Client()
logger = logging_client.logger(__name__)
allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    from app.agent import app as adk_app
    from app.agent import root_agent

    runner = Runner(
        app=adk_app,
        session_service=services.get_session_service(),
        artifact_service=services.get_artifact_service(),
        auto_create_session=True,
    )
    app.state.runner = runner
    app.state.agent_app_name = adk_app.name
    await attach_a2a_routes(
        app,
        agent=root_agent,
        runner=runner,
        task_store=InMemoryTaskStore(),
        rpc_path=f"/a2a/{adk_app.name}",
    )
    yield


app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    artifact_service_uri=services.ARTIFACT_SERVICE_URI,
    allow_origins=allow_origins,
    session_service_uri=services.SESSION_SERVICE_URI,
    otel_to_cloud=False,
    lifespan=lifespan,
)
app.title = "win-trading-agent"
app.description = "API for interacting with the Agent win-trading-agent"


@app.post("/feedback")
def collect_feedback(feedback: Feedback) -> dict[str, str]:
    """Collect and log feedback.

    Args:
        feedback: The feedback data to log

    Returns:
        Success message
    """
    logger.log_struct(feedback.model_dump(), severity="INFO")
    return {"status": "success"}


class ApproveRequest(BaseModel):
    session_id: str
    decision: str


@app.get("/", response_class=RedirectResponse)
def redirect_to_dashboard():
    return "/dashboard"


@app.get("/api/mt5/status")
def get_mt5_status():
    import MetaTrader5 as mt5
    connected = False
    details = "Using simulated Price Action data generator."
    mode = "Simulator Mode"
    try:
        login_env = os.getenv("MT5_LOGIN")
        password = os.getenv("MT5_PASSWORD", "")
        server = os.getenv("MT5_SERVER", "")

        init_success = False
        if login_env:
            try:
                login = int(login_env)
                init_success = mt5.initialize(login=login, password=password, server=server)
            except ValueError:
                details = "MT5_LOGIN environment variable must be a valid integer."
        else:
            init_success = mt5.initialize()

        if init_success:
            terminal_info = mt5.terminal_info()
            mt5.shutdown()
            if terminal_info is not None:
                connected = True
                mode = "MetaTrader 5 Connected"
                details = f"Connected to {terminal_info.name} ({terminal_info.company})"
    except Exception as e:
        details = f"Simulator fallback. MT5 initialize error: {str(e)}"

    return {
        "connected": connected,
        "mode": mode,
        "details": details
    }


@app.get("/api/signals/latest")
async def get_latest_signal():
    from app.app_utils import services
    session_service = services.get_session_service()

    res = await session_service.list_sessions(app_name="app")
    if not res.sessions:
        return {"status": "no_signals", "message": "No active trading sessions found."}

    # Sort sessions by last_update_time (handling potential None values)
    sorted_sessions = sorted(res.sessions, key=lambda s: s.last_update_time if s.last_update_time else 0, reverse=True)
    latest_session = sorted_sessions[0]

    # Retrieve full session with state
    full_session = await session_service.get_session(app_name="app", user_id=latest_session.user_id, session_id=latest_session.id)
    if not full_session:
        return {"status": "no_signals", "message": "Failed to load active session details."}

    latest_signal = full_session.state.get("latest_signal")
    if not latest_signal:
        return {"status": "no_signals", "message": "No signals generated yet in this session."}

    daily_count = full_session.state.get("user:daily_signal_count", 0)

    return {
        "status": "success",
        "session_id": full_session.id,
        "signal": latest_signal,
        "suggestions_today": daily_count,
        "suggestions_remaining": max(0, 3 - daily_count)
    }


@app.post("/api/signals/approve")
async def approve_signal(req: ApproveRequest):
    from app.app_utils import services
    from google.adk.events import Event, EventActions
    import time

    session_service = services.get_session_service()

    # List sessions to find the matching one
    res = await session_service.list_sessions(app_name="app")
    matching_session = None
    for s in res.sessions:
        if s.id == req.session_id:
            matching_session = await session_service.get_session(app_name="app", user_id=s.user_id, session_id=s.id)
            break

    if not matching_session:
        raise HTTPException(status_code=404, detail="Session not found")

    latest_signal = matching_session.state.get("latest_signal")
    if not latest_signal:
        raise HTTPException(status_code=400, detail="No active signal found in this session")

    # Update status
    latest_signal["status"] = req.decision
    latest_signal["decision_time"] = datetime.datetime.now().isoformat()

    # Record the decision by appending a state event
    event = Event(
        author="system",
        timestamp=time.time(),
        actions=EventActions(
            state_delta={
                "latest_signal": latest_signal
            }
        )
    )
    await session_service.append_event(matching_session, event)

    return {
        "status": "success",
        "message": f"Signal has been {req.decision}.",
        "signal": latest_signal
    }


@app.get("/dashboard", response_class=HTMLResponse)
def serve_dashboard():
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>WIN$ Trading Advisor Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0b0f19;
            --card-bg: rgba(30, 41, 59, 0.4);
            --border-color: rgba(255, 255, 255, 0.08);
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --color-buy: #10b981;
            --color-sell: #ef4444;
            --color-accent: #3b82f6;
            --color-warning: #f59e0b;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: flex-start;
            padding: 2rem 1rem;
            background-image: 
                radial-gradient(at 0% 0%, rgba(59, 130, 246, 0.08) 0px, transparent 50%),
                radial-gradient(at 50% 0%, rgba(16, 185, 129, 0.05) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(239, 68, 68, 0.03) 0px, transparent 50%);
        }

        .container {
            max-width: 900px;
            width: 100%;
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
        }

        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 1.5rem;
        }

        h1 {
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            background: linear-gradient(135deg, #f8fafc 30%, #94a3b8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .status-badge {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.5rem 1rem;
            border-radius: 9999px;
            background: rgba(30, 41, 59, 0.8);
            border: 1px solid var(--border-color);
            font-size: 0.875rem;
            font-weight: 500;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: var(--text-secondary);
        }

        .status-dot.connected {
            background-color: var(--color-buy);
            box-shadow: 0 0 12px var(--color-buy);
            animation: pulse-green 2s infinite;
        }

        .status-dot.simulator {
            background-color: var(--color-warning);
            box-shadow: 0 0 12px var(--color-warning);
            animation: pulse-amber 2s infinite;
        }

        @keyframes pulse-green {
            0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
            70% { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
            100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
        }

        @keyframes pulse-amber {
            0% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7); }
            70% { box-shadow: 0 0 0 6px rgba(245, 158, 11, 0); }
            100% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0); }
        }

        .grid {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 1.5rem;
        }

        @media (max-width: 768px) {
            .grid {
                grid-template-columns: 1fr;
            }
        }

        .card {
            background: var(--card-bg);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.5rem;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3), 0 4px 6px -4px rgba(0, 0, 0, 0.3);
            display: flex;
            flex-direction: column;
            gap: 1.25rem;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .card:hover {
            border-color: rgba(255, 255, 255, 0.15);
            box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.4), 0 8px 10px -6px rgba(0, 0, 0, 0.4);
        }

        .card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .card-title {
            font-size: 1.125rem;
            font-weight: 600;
            color: var(--text-primary);
        }

        .signal-badge {
            padding: 0.375rem 0.75rem;
            border-radius: 6px;
            font-size: 0.875rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .signal-badge.buy {
            background: rgba(16, 185, 129, 0.15);
            color: var(--color-buy);
            border: 1px solid rgba(16, 185, 129, 0.3);
            box-shadow: 0 0 10px rgba(16, 185, 129, 0.1);
        }

        .signal-badge.sell {
            background: rgba(239, 68, 68, 0.15);
            color: var(--color-sell);
            border: 1px solid rgba(239, 68, 68, 0.3);
            box-shadow: 0 0 10px rgba(239, 68, 68, 0.1);
        }

        .signal-badge.pending {
            background: rgba(245, 158, 11, 0.15);
            color: var(--color-warning);
            border: 1px solid rgba(245, 158, 11, 0.3);
        }

        .levels-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1rem;
            border-top: 1px solid var(--border-color);
            border-bottom: 1px solid var(--border-color);
            padding: 1.25rem 0;
        }

        .level-item {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.375rem;
        }

        .level-label {
            font-size: 0.75rem;
            font-weight: 500;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .level-value {
            font-size: 1.5rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }

        .level-value.entry {
            color: var(--text-primary);
        }

        .level-value.tp {
            color: var(--color-buy);
        }

        .level-value.sl {
            color: var(--color-sell);
        }

        .reasoning-box {
            font-size: 0.875rem;
            line-height: 1.6;
            color: var(--text-secondary);
            background: rgba(15, 23, 42, 0.3);
            padding: 1rem;
            border-radius: 8px;
            border: 1px solid var(--border-color);
        }

        .button-group {
            display: flex;
            gap: 1rem;
            margin-top: 0.5rem;
        }

        button {
            flex: 1;
            padding: 0.875rem;
            border-radius: 8px;
            font-size: 0.875rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
            border: none;
            outline: none;
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 0.5rem;
        }

        button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }

        .btn-approve {
            background: var(--color-buy);
            color: #0b0f19;
            box-shadow: 0 4px 14px rgba(16, 185, 129, 0.4);
        }

        .btn-approve:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(16, 185, 129, 0.6);
        }

        .btn-reject {
            background: transparent;
            color: var(--color-sell);
            border: 1px solid rgba(239, 68, 68, 0.4);
        }

        .btn-reject:hover:not(:disabled) {
            background: rgba(239, 68, 68, 0.08);
            transform: translateY(-2px);
        }

        .decision-banner {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.75rem;
            padding: 1rem;
            border-radius: 8px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            font-size: 0.875rem;
            margin-top: 0.5rem;
            animation: slide-up 0.3s ease-out;
        }

        .decision-banner.approved {
            background: rgba(16, 185, 129, 0.15);
            color: var(--color-buy);
            border: 1px solid rgba(16, 185, 129, 0.3);
        }

        .decision-banner.rejected {
            background: rgba(239, 68, 68, 0.15);
            color: var(--color-sell);
            border: 1px solid rgba(239, 68, 68, 0.3);
        }

        @keyframes slide-up {
            from { transform: translateY(10px); opacity: 0; }
            to { transform: translateY(0); opacity: 1; }
        }

        .sidebar {
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
        }

        .stat-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 0.75rem;
        }

        .stat-item:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }

        .stat-label {
            font-size: 0.875rem;
            color: var(--text-secondary);
        }

        .stat-value {
            font-size: 1.125rem;
            font-weight: 700;
            color: var(--text-primary);
        }

        .no-signal-state {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 5rem 2rem;
            color: var(--text-secondary);
            text-align: center;
            gap: 1rem;
        }

        .no-signal-icon {
            font-size: 3rem;
            opacity: 0.3;
        }

        .toast {
            position: fixed;
            bottom: 2rem;
            right: 2rem;
            background: #1e293b;
            border: 1px solid var(--border-color);
            border-left: 4px solid var(--color-accent);
            padding: 1rem 1.5rem;
            border-radius: 8px;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.5);
            display: flex;
            align-items: center;
            gap: 0.75rem;
            transform: translateY(100px);
            opacity: 0;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            z-index: 1000;
        }

        .toast.show {
            transform: translateY(0);
            opacity: 1;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>WIN$ Trading Advisor</h1>
            <div class="status-badge">
                <span id="mt5-dot" class="status-dot"></span>
                <span id="mt5-text">Checking connection...</span>
            </div>
        </header>

        <div class="grid">
            <main id="main-content">
                <div class="card no-signal-state">
                    <div class="no-signal-icon">📊</div>
                    <h3>Connecting to agent backend...</h3>
                    <p>Fetching the latest trading signal and levels.</p>
                </div>
            </main>

            <aside class="sidebar">
                <div class="card">
                    <h3 class="card-title">Daily Statistics</h3>
                    <div style="display: flex; flex-direction: column; gap: 0.75rem; margin-top: 0.5rem;">
                        <div class="stat-item">
                            <span class="stat-label">Suggestions Limit</span>
                            <span class="stat-value">3 / Day</span>
                        </div>
                        <div class="stat-item">
                            <span class="stat-label">Suggestions Today</span>
                            <span id="stat-today" class="stat-value">-</span>
                        </div>
                        <div class="stat-item">
                            <span class="stat-label">Remaining Today</span>
                            <span id="stat-remaining" class="stat-value">-</span>
                        </div>
                    </div>
                </div>

                <div class="card">
                    <h3 class="card-title">Risk Management</h3>
                    <p style="font-size: 0.8125rem; color: var(--text-secondary); line-height: 1.5;">
                        This agent operates strictly as a <strong>Signal Advisor</strong>. It will propose levels but is programmatically blocked from executing order transactions. All operations require manual approval.
                    </p>
                </div>
            </aside>
        </div>
    </div>

    <div id="toast" class="toast">
        <span id="toast-message">Notification message</span>
    </div>

    <script>
        let currentSessionId = null;
        let isPolling = false;

        async function fetchStatus() {
            try {
                const response = await fetch('/api/mt5/status');
                const data = await response.json();
                const dot = document.getElementById('mt5-dot');
                const text = document.getElementById('mt5-text');
                
                dot.className = 'status-dot';
                if (data.connected) {
                    dot.classList.add('connected');
                } else {
                    dot.classList.add('simulator');
                }
                text.innerText = data.mode;
            } catch (err) {
                console.error("Error fetching MT5 status:", err);
            }
        }

        async function fetchLatestSignal() {
            if (isPolling) return;
            try {
                const response = await fetch('/api/signals/latest');
                const data = await response.json();
                
                const statToday = document.getElementById('stat-today');
                const statRemaining = document.getElementById('stat-remaining');
                
                if (data.status === 'success') {
                    currentSessionId = data.session_id;
                    statToday.innerText = data.suggestions_today;
                    statRemaining.innerText = data.suggestions_remaining;
                    
                    renderSignalCard(data.signal);
                } else {
                    statToday.innerText = '0';
                    statRemaining.innerText = '3';
                    renderEmptyState(data.message || 'No active signal.');
                }
            } catch (err) {
                console.error("Error fetching signal:", err);
            }
        }

        function renderEmptyState(message) {
            const mainContent = document.getElementById('main-content');
            mainContent.innerHTML = `
                <div class="card no-signal-state">
                    <div class="no-signal-icon">💤</div>
                    <h3>No Active Signals</h3>
                    <p>${message}</p>
                    <p style="font-size: 0.8125rem; margin-top: 1rem; opacity: 0.7;">
                        Run the agent via CLI to propose a new signal:<br>
                        <code>agents-cli run "propose a signal for WIN$"</code>
                    </p>
                </div>
            `;
        }

        function renderSignalCard(signal) {
            const mainContent = document.getElementById('main-content');
            const isBuy = signal.reasoning.toLowerCase().includes('buy') || signal.reasoning.toLowerCase().includes('long');
            const direction = isBuy ? 'BUY' : 'SELL';
            const badgeClass = isBuy ? 'buy' : 'sell';
            
            let actionHtml = '';
            if (signal.status === 'pending') {
                actionHtml = `
                    <div class="button-group">
                        <button id="btn-reject" class="btn-reject" onclick="handleDecision('rejected')">Reject Signal</button>
                        <button id="btn-approve" class="btn-approve" onclick="handleDecision('approved')">Approve Signal</button>
                    </div>
                `;
            } else {
                const bannerClass = signal.status === 'approved' ? 'approved' : 'rejected';
                const icon = signal.status === 'approved' ? '✅' : '❌';
                actionHtml = `
                    <div class="decision-banner ${bannerClass}">
                        <span>${icon} Signal ${signal.status.toUpperCase()}</span>
                    </div>
                `;
            }

            mainContent.innerHTML = `
                <div class="card">
                    <div class="card-header">
                        <h3 class="card-title">Latest Signal Proposal</h3>
                        <span class="signal-badge ${badgeClass}">${direction}</span>
                    </div>
                    
                    <div class="levels-grid">
                        <div class="level-item">
                            <span class="level-label">Entry</span>
                            <span class="level-value entry">${signal.entry.toFixed(2)}</span>
                        </div>
                        <div class="level-item">
                            <span class="level-label">Target (TP)</span>
                            <span class="level-value tp">${signal.take_profit.toFixed(2)}</span>
                        </div>
                        <div class="level-item">
                            <span class="level-label">Stop Loss (SL)</span>
                            <span class="level-value sl">${signal.stop_loss.toFixed(2)}</span>
                        </div>
                    </div>

                    <div style="display: flex; flex-direction: column; gap: 0.5rem;">
                        <span class="level-label">Price Action Reasoning</span>
                        <div class="reasoning-box">${signal.reasoning}</div>
                    </div>

                    ${actionHtml}
                </div>
            `;
        }

        async function handleDecision(decision) {
            if (!currentSessionId) return;
            
            const btnApprove = document.getElementById('btn-approve');
            const btnReject = document.getElementById('btn-reject');
            
            if (btnApprove) btnApprove.disabled = true;
            if (btnReject) btnReject.disabled = true;
            
            isPolling = true;
            
            try {
                const response = await fetch('/api/signals/approve', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        session_id: currentSessionId,
                        decision: decision
                    })
                });
                
                const data = await response.json();
                if (data.status === 'success') {
                    showToast(`Signal successfully ${decision}!`);
                    renderSignalCard(data.signal);
                } else {
                    showToast('Failed to record decision.', 'error');
                }
            } catch (err) {
                console.error("Error submitting decision:", err);
                showToast('Network error submitting decision.', 'error');
            } finally {
                isPolling = false;
                if (btnApprove) btnApprove.disabled = false;
                if (btnReject) btnReject.disabled = false;
            }
        }

        function showToast(message, type = 'success') {
            const toast = document.getElementById('toast');
            const toastMsg = document.getElementById('toast-message');
            toastMsg.innerText = message;
            toast.style.borderLeftColor = type === 'success' ? 'var(--color-buy)' : 'var(--color-sell)';
            toast.classList.add('show');
            setTimeout(() => {
                toast.classList.remove('show');
            }, 3000);
        }

        fetchStatus();
        fetchLatestSignal();
        
        setInterval(fetchStatus, 5000);
        setInterval(fetchLatestSignal, 3000);
    </script>
</body>
</html>"""
    return HTMLResponse(content=html_content, status_code=200)


# Main execution
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

