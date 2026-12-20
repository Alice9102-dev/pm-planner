# Agent-Based Predictive Maintenance Planner

## Run
    python -m venv venv ; (Windows) venv\Scripts\activate  |  (Mac/Linux) source venv/bin/activate
    pip install -r requirements.txt
    ollama pull llama3.2          # optional, for the LLM features
    streamlit run app.py

## Tabs
Manual check: agents inspect one engine and ask you before repairing (human in the loop).
Autonomous check: agents check and fix the whole fleet without asking, then report.
Simulation: engine and technician agents over 90 days; compares four policies, ablation, negotiation transcript.
Report: every action logged, with CSV downloads.   Analysis: fleet, model accuracy, schedule, what-if, one engine.
Ask the assistant: local LLM that calls tools.     How it works: pipeline diagram.

## Agents
Monitor, Diagnosis, Evidence, Planning, Safety, Technician, Grounding, Coordinator (LangGraph).
Memory: checkpointer (short-term), SQLite memory.db (long-term). RAG: BM25. MCP: predict_rul and diagnose_engine via an MCP client.

## Results (FD001 test, 100 engines): MAE / RMSE
Random Forest 9.01 / 12.52, LSTM 9.76 / 13.58, Transformer 10.89 / 14.27 (the baseline wins; LSTM feeds the planner).

## Other commands
python seeds.py (5 seeds; add --deep for LSTM/Transformer) | python sim.py (policy table) | python models.py (retrain) | python evaluate.py (scenarios) | python mcp_server.py (MCP over stdio)

## Added in this version
Simulation (sim.py), Planning/Safety negotiation, technician certification limit (sidebar), ablation, 5-seed Random Forest check (8.94 ± 0.14 MAE), Precision@5 (0.67, labels derived from how documents were written), engine_history chat tool.

## Limits (state in the report)
30 template-written documents, keyword retrieval only. FD001 has one fault type. Repairs, costs, technicians and parts are simulated.
LLM features are untested with a live Ollama model. Deep models were not repeated over seeds here (run seeds.py --deep). FD002-FD004, real manuals and embeddings are not done.

## Deploy (Streamlit Community Cloud)
Push the contents of this folder (app.py at the top level) to a GitHub repo, then at share.streamlit.io choose the repo, branch main, file app.py, Python 3.12.
requirements.txt is the deployment set and needs no PyTorch. Use requirements-train.txt only to retrain (models.py, seeds.py).
On the cloud, Ollama is not available. Add ANTHROPIC_API_KEY in the app's Secrets and the chat and agent reports use Claude instead (sidebar shows which one is in use). Never put the key in the code. Records are shared by all visitors and reset when the app restarts.
