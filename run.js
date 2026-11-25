/* 

cd "P:\ECG Interpretation Online\ecg-backend"
.\venv\Scripts\Activate.ps1
uvicorn main:app --reload

cd "P:\ECG Interpretation Online\ecg-frontend"
npm run dev

*/

/*
1. Start the Backend Server (FastAPI + Uvicorn)

Open a PowerShell terminal and run:

powershell
cd "P:\ECG Interpretation Online\ecg-backend"
.\venv\Scripts\uvicorn.exe main:app --host 127.0.0.1 --port 8000
API Base URL: http://127.0.0.1:8000
Interactive Swagger Docs: http://127.0.0.1:8000/docs (Optional: add --reload at the end during development if you want auto-restart on code edits.)
2. Start the Frontend Server (React + Vite)

Open a second PowerShell terminal and run:

powershell
cd "P:\ECG Interpretation Online\ecg-frontend"
npm run dev -- --host 127.0.0.1
Frontend UI URL: http://127.0.0.1:5173
3. Optional Verification Command

Once the backend is running on port 8000, you can verify the 4 benchmark scans at any time from the project root:

powershell
cd "P:\ECG Interpretation Online"
.\ecg-backend\venv\Scripts\python.exe real_truth_test.py
*/ 