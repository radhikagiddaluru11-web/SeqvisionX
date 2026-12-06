# Phase 18 Frontend Auth Integration Report (`Review/`)

- **Auth Client (`Review/src/api/client.ts`, `auth.ts`):** Uses `credentials: "include"` across `fetch` and `XMLHttpRequest`, reads `seqvisionx_csrf` cookie to inject `X-CSRF-Token` on state-changing requests, performs singleflight `/auth/refresh` on `401`, and keeps zero sensitive tokens in `localStorage`.
- **Auth State & Route Guard (`AuthContext.tsx`, `ProtectedRoute.tsx`):** Wraps `/dashboard`, `/dataset`, `/sequences`, `/prediction`, `/explainability`, `/evaluation`, `/monitoring`, and `/research`; cleanly redirects unauthenticated/expired visits to `/login`.
- **UI Screens (`LoginPage.tsx`, `RegisterPage.tsx`, `AppLayout.tsx`):** Styled consistently with the `Review` Liquid Glass dark UI, including signed-in user identity indicator and clean sign-out action resetting `SeqVisionContext`.
