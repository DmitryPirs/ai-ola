# ADR-001: Domain, Data Sources, and Risks

## Status

Accepted

## Context

The `ai-ola` project is a corporate AI platform that will process internal company data to build search, recommendation, or analytical AI services. At the end of Week 0, the infrastructure (PostgreSQL, Qdrant, Redis, Keycloak) is already deployed, and it is necessary to document **what data the platform will consume, where it comes from, and what legal/technical constraints apply**.

Without this document, later stages (ZenML pipelines, model training, inference) will lack a clear basis for deciding which datasets are permissible and which introduce risk to the company.

## Decision

### 1. Platform Domain

**AI-OLA** is a corporate platform for:

- **Search and question answering** over internal documents (RAG on Qdrant);
- **Analysis and classification** of corporate text data;
- **Automation** of routine information-processing tasks for departments (HR, Finance, Engineering).

The platform is not a public product: access is restricted to authenticated employees via Keycloak, with role-based access control through the "departments" and "projects" groups.

### 2. Data Sources (minimum 3)

| #   | Source                                                             | Data Type                                           | Purpose                                             | Access Method                                                 |
| --- | ------------------------------------------------------------------ | --------------------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------- |
| 1   | **Internal PostgreSQL** (`infra-postgres`)                         | Structured records (metadata, reference data, logs) | Storage of service information and pipeline results | Direct connection via `psycopg` / SQLAlchemy                  |
| 2   | **Corporate documents** (PDF, DOCX, Markdown)                      | Unstructured text                                   | RAG search, summarization, Q&A                      | Ingestion via ZenML pipeline → chunking → embeddings → Qdrant |
| 3   | **External API** (e.g., public reference data, industry standards) | JSON / XML                                          | Data enrichment, validation                         | HTTP client (`httpx`) with Redis caching                      |

> **Note**: specific URLs/file names for sources #2 and #3 will be refined as the project evolves. For Week 0, it is sufficient to record the _categories_ of sources and their legal status.

### 3. Risks and Constraints

#### 3.1 Data Licenses

- **Corporate documents** (source #2): owned by the company. Use in the AI platform is permitted for internal purposes only. **Transferring document fragments to external APIs** (OpenAI, Anthropic, etc.) without explicit approval from the legal department is **prohibited**.
- **External APIs** (source #3): the license of each source must be verified. Data under **CC BY-NC** (Non-Commercial) licenses must not be used in commercial products. Data without an explicit license should be treated as "all rights reserved" and must not be used without written permission.
- **Models and weights**: if the platform uses pre-trained models from Hugging Face, the license of each model must be verified (Apache 2.0 and MIT are acceptable; the Llama Community License has usage-scale restrictions).

#### 3.2 Personal Data (PII)

- Corporate documents (source #2) may contain **personal data of employees** (names, job titles, contact details, salary information).
- **Requirement**: before indexing into Qdrant, **anonymization/pseudonymization** of PII must be performed, or the system must ensure that search and answer generation do not expose PII to unauthorized users.
- **Keycloak groups** ("departments", "projects") must be used for access separation: an HR employee must not see Engineering documents, and vice versa.

#### 3.3 Model Usage Constraints

- **Local inference** (Ollama, vLLM) is preferred for data containing PII or trade secrets.
- **External APIs** (OpenAI, ...) are permitted only for data that has been verified to contain no PII and no commercially sensitive information.
- **Logs and tracing** (Langfuse/Opik): PII masking must be configured for prompts and responses so that sensitive data is not stored in observability systems.

## Consequences

### Positive

- A clear boundary is established: which data may be processed and which may not.
- Legal review during platform piloting is simplified.
- Keycloak groups acquire a concrete purpose (access separation between departments' data).

### Negative / Trade-offs

- **PII anonymization** adds a pipeline step and may reduce search quality (e.g., if names were key entities in a document).
- **Avoiding external APIs** for sensitive data means that a local model will be required for some tasks, increasing GPU/memory requirements.
- **License verification** for each external source is manual work at the start; in the future, automation will be needed (e.g., a source registry with a `license` field).

### Review Conditions

This ADR should be revisited if:

- A new data source with a different license or sensitivity category is introduced.
- The company obtains permission to use external APIs for PII data (e.g., a DPA is signed with the provider).
- The platform extends beyond internal use (e.g., becomes available to partners).
