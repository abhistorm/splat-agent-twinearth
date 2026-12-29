# TwinEarth.ai in VS Code — step by step

## 1. Code lao (ek baar)
```powershell
git clone https://github.com/abhistorm/splat-agent-twinearth.git
cd splat-agent-twinearth
code .
```

## 2. Sabse aasan tareeka (ek command)
VS Code me Terminal kholo (`` Ctrl+` ``) aur chalao:

**Windows (PowerShell):**
```powershell
.\run_local.ps1
```
**Mac/Linux:**
```bash
./run_local.sh
```

Ye khud `.venv` banayega, dependencies install karega, 48 tests chalayega,
phir website start karega. Browser me kholo: http://127.0.0.1:8000
API docs: http://127.0.0.1:8000/docs

## 3. VS Code ke andar se (F5 wala tareeka)
1. Python extension install karo (VS Code khud suggest karega).
2. Upar wali ek command ek baar chala lo taaki `.venv` ban jaye.
3. Left side **Run and Debug** (play icon) → **"TwinEarth.ai: Run Website (uvicorn)"** → ▶ dabao.
4. Tests ke liye: **"TwinEarth.ai: Run All Tests"** ya Testing panel (flask icon).
5. CLI demo: **"TwinEarth.ai: CLI Plan Demo"**.

## 4. Teen jagah, teen kaam
| Jagah | Link / tareeka | Kaam |
|---|---|---|
| **VS Code (local)** | `.\run_local.ps1` → http://127.0.0.1:8000 | Code likho, debug karo, tests chalao |
| **GitHub** | https://github.com/abhistorm/splat-agent-twinearth | Code ka ghar — `git push` se update |
| **Website (live)** | https://twinearth-ai.vercel.app (+ Render mirror) | Duniya ko dikhao, evaluator ko bhejo |

Local me kuch badlo → test karo → `git add -A; git commit -m "..."; git push`
→ GitHub update → website auto-deploy.
