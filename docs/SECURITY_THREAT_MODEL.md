# DeepFake SecureBank — Security Threat Model & Risk Assessment

**Document Version:** 1.0.0  
**Status:** Completed (Step 04)  
**Methodology:** STRIDE (Spoofing, Tampering, Repudiation, Information Disclosure, Denial of Service, Elevation of Privilege)  
**Standard Compliance:** NIST SP 800-63B, OWASP ASVS 4.0, PCI-DSS Guidance

---

## 1. System Assets & Trust Boundaries

```
[Untrusted Public Internet / Client Workstation]
                   │
         [Trust Boundary 1: Perimeter / API Gateway]
                   │
                   ▼
       [FastAPI Application Service (backend/)]
         - Rate Limiter (sliding window)
         - JWT Verifier (HS256 signature, claims)
         - RBAC Policy Enforcer
                   │
         [Trust Boundary 2: Internal Application Services]
                   │
                   ▼
       [Relational Database (SQLite / PostgreSQL)]
         - users (Argon2id hashes)
         - revoked_tokens (SHA-256 JTI digests)
         - audit_logs (append-only trail)
```

### High-Value Assets
1. **User Credentials & Password Hashes:** Access to the banking portal for KYC analysis.
2. **Access Tokens (JWT):** Short-lived credentials granting API access.
3. **Audit Trails:** Regulatory compliance and evidence of KYC decisions.
4. **KYC Verification Sessions & Media Metadata:** Records of customer verification attempts.
5. **AI Model Artifacts & Evaluation Baselines:** Model weights and calibration metrics.

---

## 2. STRIDE Threat Analysis & Mitigations

| Threat Category | Potential Threat & Attack Vector | Impact | Mitigations Implemented (Step 04) |
| :--- | :--- | :--- | :--- |
| **Spoofing** | Forged JWT access tokens with arbitrary `sub` or `role`. | Critical | Strict HMAC-SHA256 signature verification with minimum 32-character high-entropy secret; strict algorithm whitelist (rejects `"none"` and unconfigured algorithms). |
| **Spoofing** | Presentation attacks and synthetic deepfake spoofing. | Critical | Addressed in AI roadmap steps (Steps 08, 11, 13, 14, 15). Step 04 isolates authentication from media verification. |
| **Tampering** | Replaying revoked access tokens following staff offboarding. | High | Database-backed persistent revocation table (`revoked_tokens`) storing SHA-256 digests of JTI claims. Checked on every authenticated request. |
| **Tampering** | In-flight payload modification. | High | Enforced JSON schemas via Pydantic v2 with strict type validation. Mandatory HTTPS in production deployment. |
| **Repudiation** | Operator denies performing verification decision or administrative action. | High | Append-only `AuditLog` records linking actor user UUID, structured event type, UTC timestamp, and correlation ID. |
| **Information Disclosure** | Credential stuffing and account enumeration via login error messages. | Medium | Generic login error responses (`"Invalid email or password."`) returned identically for unknown emails, wrong passwords, and deactivated accounts. |
| **Information Disclosure** | Leakage of password hashes or bearer tokens in API responses or logs. | High | Response schemas explicitly exclude `password_hash`. Audit log sanitizer actively filters out `password`, `token`, and `secret` keys. |
| **Denial of Service** | Argon2id CPU exhaustion via excessively long password inputs. | Medium | Password policy strictly caps candidate passwords at 128 characters; in-memory sliding window rate limiter blocks brute force attacks (max 5 failed attempts per 60s). |
| **Denial of Service** | Storage exhaustion via unbounded dataset downloads. | High | Mandatory architectural policy strictly enforces a **10 GB maximum per individual dataset** across all acquisition workflows. |
| **Elevation of Privilege** | Client crafts registration payload requesting `admin` role. | Critical | Public registration endpoint (`/register`) hardcodes the assigned role to `UserRole.ANALYST`; user input cannot override role. |
| **Elevation of Privilege** | User retains stale privileges inside token claims after database demotion. | High | Authorization dependencies (`require_roles`) query the fresh `User` record directly from the database on every protected request. |

---

## 3. Residual Risks & Production Requirements

1. **Distributed Rate Limiting:** The development in-memory rate limiter is process-local. Production deployments must configure Redis-backed rate limiting or upstream API gateway controls.
2. **Key Rotation Protocol:** JWT signing secrets should be managed in an enterprise secrets manager (e.g. AWS Secrets Manager, HashiCorp Vault, Google Cloud Secret Manager) and rotated periodically.
3. **HTTPS / TLS Enforcement:** In production, HSTS and TLS 1.3 must be enforced at the reverse proxy (Nginx / Cloudflare / Envoy).
