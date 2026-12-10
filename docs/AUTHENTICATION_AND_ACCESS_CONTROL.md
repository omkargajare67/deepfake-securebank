# DeepFake SecureBank — Authentication & Access Control Specification

**Document Version:** 1.0.0  
**Status:** Completed (Step 04)  
**Security Level:** High-Assurance Banking Architecture  
**Dependencies:** `pwdlib[argon2]>=0.2.0`, `pyjwt>=2.8.0`, `fastapi>=0.110.0`, `pydantic>=2.6.0`, `sqlalchemy>=2.0.0`

---

## 1. Overview & Security Architecture

DeepFake SecureBank implements a zero-trust, privacy-conscious authentication and authorization subsystem designed for banking authentication and Video KYC operators.

```
                      +---------------------------------------+
                      |       Client / KYC Workstation        |
                      +---------------------------------------+
                                          |
                      1. Bearer Token     |  Rate Limiting Filter
                                          v  (Sliding Window)
                      +---------------------------------------+
                      |         FastAPI Route Handler         |
                      +---------------------------------------+
                                          |
                      2. decode_access_token() (PyJWT HS256)
                                          v
                      +---------------------------------------+
                      |    JWT Claims & Algorithm Verifier    |
                      +---------------------------------------+
                                          |
                      3. JTI Hash Lookup  | 4. Fresh User Query
                                          v
                      +---------------------------------------+
                      |        SQLite / PostgreSQL DB         |
                      |  - revoked_tokens (jti_hash SHA-256)  |
                      |  - users (argon2id password_hash)     |
                      |  - audit_logs (append-only trail)     |
                      +---------------------------------------+
```

---

## 2. Password Security & Hashing Policy

### 2.1 Cryptographic Standard: Argon2id
Password hashing is handled exclusively via `pwdlib` utilizing the `argon2id` variant:
* **Memory-hard hashing** resisting specialized GPU and ASIC parallel brute-force crackers.
* **Salt generation:** 16 cryptographically secure random bytes generated per hash.
* **Constant-time verification:** Eliminates timing side-channel attacks during authentication.
* **Transparent re-hashing (`needs_rehash`):** Enables transparent upgrades when security parameters change without forcing mass password resets.

### 2.2 Password Validation Policy
* **Minimum Length:** 12 characters (enforces passphrase complexity without frustrating users).
* **Maximum Length:** 128 characters (prevents CPU resource exhaustion and hashing DoS attacks).
* **Character Freedom:** Spaces, emojis, punctuation, and multi-word passphrases are explicitly permitted.
* **Rejections:** Empty strings, whitespace-only entries, and strings with embedded null bytes (`\x00`) are rejected immediately.

---

## 3. JWT Access Token Specification

### 3.1 Token Format and Algorithm
* **Algorithm:** HMAC-SHA256 (`HS256`).
* **Algorithm Whitelist:** Tokens signed with any algorithm other than `HS256` (including `"none"` and public key confusion algorithms) are rejected unconditionally.
* **Default Lifetime:** 15 minutes (`ACCESS_TOKEN_EXPIRE_MINUTES=15`).

### 3.2 Standard Claims Payload
```json
{
  "sub": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "jti": "d3b07384-d113-48b4-82a9-7c8702b8b991",
  "iat": 1798329600,
  "exp": 1798330500,
  "iss": "deepfake-securebank",
  "aud": "securebank-api"
}
```

* **`sub`**: UUID identifier of the authenticated `User`.
* **`jti`**: Cryptographically unique UUID per token instance, enabling granular revocation.
* **`iat` & `exp`**: UTC integer epoch timestamps.
* **`iss` & `aud`**: Issuer and audience claims verified strictly on every request.
* **Privacy Guarantee:** No passwords, email addresses, names, or customer banking details are ever embedded in JWT claims.

---

## 4. Token Revocation & Logout Mechanism

### 4.1 Persistent Database Revocation (`revoked_tokens`)
Standard stateless JWT tokens cannot be invalidated prior to expiration if a client disconnects or an operator account is compromised. DeepFake SecureBank solves this with a lightweight, privacy-preserving database lookup:
1. When `/api/v1/auth/logout` is called, the server extracts `jti` and `exp`.
2. Computes the SHA-256 digest: `jti_hash = sha256(jti)`.
3. Records `(jti_hash, token_expires_at, revoked_at)` in the `revoked_tokens` table.
4. Future requests presenting that token are rejected with HTTP 401 Unauthorized (`"Token has been revoked"`).
5. **Zero Bearer Token Storage:** The raw bearer token is never stored in the database.

### 4.2 Automated Pruning (`cleanup_expired_revocations`)
To prevent unbounded database growth, revocation records where `token_expires_at <= utc_now()` can be safely purged via `/api/v1/auth/cleanup-revocations` or a scheduled maintenance job without risk of revoked token re-use.

---

## 5. Role-Based Access Control (RBAC)

### 5.1 Roles and Hierarchy
Defined in `backend.database.models.user.UserRole`:
* **`admin`**: Full administrative management, security configuration, model registry administration, and token revocation pruning.
* **`analyst`**: Default least-privileged staff role assigned upon public registration. Analyzes video KYC sessions and inspects deepfake detection signals.
* **`officer`**: Senior compliance officer authorized to review manual flags and confirm final fraud decisions.
* **`auditor`**: Read-only oversight role with access to security and operational audit logs.

### 5.2 Dynamic Database Enforcement
Unlike naive implementations that trust the role claim embedded inside a static JWT, DeepFake SecureBank's authorization dependencies (`require_roles(...)`) fetch the **fresh user record from the database**:
* If an administrator revokes a user's role or deactivates their account in the database, the change takes effect immediately on the very next API request, without waiting for the 15-minute token to expire.

---

## 6. Authentication API Endpoints

| Method | Endpoint | Auth Required | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/auth/register` | None | Register new analyst account (returns HTTP 201) |
| `POST` | `/api/v1/auth/login` | None | Authenticate credentials; returns bearer token (HTTP 200) |
| `POST` | `/api/v1/auth/logout` | Bearer Token | Revoke active access token (HTTP 200) |
| `GET` | `/api/v1/auth/me` | Bearer Token | Retrieve authenticated user profile (HTTP 200) |
| `GET` | `/api/v1/auth/admin-check` | Bearer (`admin`) | RBAC test probe verifying admin authorization (HTTP 200) |
| `POST` | `/api/v1/auth/cleanup-revocations`| Bearer (`admin`) | Prune naturally expired revocation entries (HTTP 200) |
| `GET` | `/health` | None | Public health and readiness check probe (HTTP 200) |

---

## 7. Rate Limiting & Abuse Protection

### 7.1 Development Implementation
An in-memory sliding-window limiter is implemented in `backend/security/rate_limit.py`:
* **Failed Login Limit:** 5 failed attempts per IP + normalized email within 60 seconds (`RATE_LIMIT_LOGIN_ATTEMPTS=5`).
* **Successful Login Reset:** Resets failed counter on success.
* **Registration Limit:** 10 attempts per IP within 60 seconds.
* **Response on Violation:** HTTP 429 Too Many Requests with standard `Retry-After: <seconds>` response header.

### 7.2 Production Limitations & Migration Path
> [!WARNING]
> The current rate limiter is process-local and thread-safe. In a multi-worker or containerized production deployment (e.g. Uvicorn with multiple workers or Kubernetes pods), each process maintains its own sliding window. For production deployment, rate limiting must be offloaded to a distributed Redis backend or configured at the API Gateway level (e.g. AWS WAF, Cloud Armor, Kong).

---

## 8. Security Event Audit Logging

All security-critical authentication transitions record structured entries in `backend.database.models.AuditLog`:
* `AUTH_REGISTRATION_SUCCESS`
* `AUTH_REGISTRATION_FAILED`
* `AUTH_LOGIN_SUCCESS`
* `AUTH_LOGIN_FAILED`
* `AUTH_LOGOUT_SUCCESS`
* `AUTH_UNAUTHORIZED_ACCESS`
* `AUTH_FORBIDDEN_ACCESS`

**Data Minimization Rules:**
* Sanitizer filters out `password`, `password_hash`, `token`, and `secret` keys from JSON details.
* Generic error narratives prevent account enumeration.
* Audit persistence failure logs an internal error without crashing authentication.

---

## 9. Verification & Testing

Run the dedicated Step 04 authentication test suite:
```powershell
python -m pytest tests/test_step04_authentication.py -v
```

Run the full comprehensive test suite:
```powershell
python -m pytest tests/ -v
```

---

## 10. Dataset Management Reminder (Mandatory Policy)

> [!IMPORTANT]
> **Strict Limit: Maximum 10 GB per Individual Dataset**  
> Step 04 downloads no external datasets. All future dataset acquisitions in Steps 07 and 10 must strictly respect the maximum size limit of 10 GB per dataset.
