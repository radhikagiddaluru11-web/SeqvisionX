# Authorization & RBAC (`api/core/security.py`)

## Roles
- `analyst` (default on registration): Upload/profile/prepare/delete own datasets, run predictions, early-stage forecasts, XAI explanations, model comparisons, own monitoring evaluations, and read own audit events.
- `admin`: Retains `analyst` permissions plus access to `/api/v1/seqvisionx/auth/admin/overview` and global audit event visibility in `/api/v1/seqvisionx/auth/audit-events`.

## Enforcement Pattern
- Every sensitive `/api/v1/seqvisionx/*` route injects `Depends(get_authenticated_user)`.
- Admin routes use `Depends(require_roles("admin"))`; non-admin callers receive `HTTP 403 Forbidden` and generate an `AUTHZ_DENIED` audit record.
- Public `/api/v1/seqvisionx/*` routes are strictly restricted to:
  - `GET /api/v1/seqvisionx/health`
  - `GET /api/v1/seqvisionx/ready`
  - `POST /api/v1/seqvisionx/auth/register`
  - `POST /api/v1/seqvisionx/auth/login`
  - `POST /api/v1/seqvisionx/auth/refresh`
  - `POST /api/v1/seqvisionx/auth/logout`
