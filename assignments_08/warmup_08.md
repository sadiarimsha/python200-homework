Cloud Concepts

Q1. Cloud: rent and pay for what you use. Own servers: pay up front and maintain them.

Q2. Vertical: a bigger machine (job needs more RAM). Horizontal: more machines (website traffic grows).

Viral app: horizontal, servers share traffic.
Model training: vertical, needs a stronger machine.
10,000 files: horizontal, work can be split.

Q3.
Gmail: SaaS, ready-to-use app.
Azure VMs: IaaS, raw machines.
AWS S3: IaaS, raw storage.
GitHub Codespaces: PaaS, hosted coding environment.
Snowflake: SaaS, fully managed warehouse.
Supabase: BaaS, ready-made backend.
IaaS (Azure VMs): I manage OS, software, code and data.
PaaS (Azure App Service): I manage code, settings and data.
SaaS (Gmail): I manage my account and content.

Q4. A ready-made data platform running on cloud providers, unlike building it yourself on AWS or GCP. Gain speed; give up some control and maybe pay more.

Q5. Small data and compute needs that one machine can handle.

Cloud Landscape

Q1.
AWS: most services; startups and large companies.
GCP: data and ML; analytics teams.
Azure: Microsoft integration; enterprise and government.

Q2.
Access: Supabase signup is easier than Azure setup.
Learning: SQL tables transfer better than file storage.
Pipeline: raw and enriched tables are easy to check.

Reflection: choose by fit, access and cost, not name.

Q3.

1. Object storage: AWS S3.
2. Compute: AWS EC2 (GPU).
3. Serverless compute: AWS Lambda.
4. LLM API: Azure OpenAI.

Q4. Project: nonprofit volunteer hours tracker with weekly summaries. Stack: Supabase (data), AWS Lambda (schedule), Azure OpenAI (summary). One provider is simpler to manage and bill, but limits choice and makes switching harder.
