# SeqVisionX Frontend

Liquid Glass & Spatial UI React + TypeScript application for SeqVisionX.

## Stack
- React 19 + TypeScript + Vite
- Tailwind CSS v4 (`@tailwindcss/vite`)
- Framer Motion
- Recharts
- Lucide Icons

## Local Development

1. Start the FastAPI backend from `SeqVisionX/`:
   ```bash
   uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
2. Start the frontend dev server from `SeqVisionX/frontend/`:
   ```bash
   npm install
   npm run dev
   ```
3. Optional environment variable (defaults to `/api` via Vite proxy):
   ```bash
   VITE_API_URL=http://127.0.0.1:8000/api
   ```

## Production Build
```bash
npm run build
```
