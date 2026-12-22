# Phase 1 AWS Setup, Deployment & Full-ZIP Bootstrap Guide

Target region for all resources: **`ap-south-1` (Mumbai)**.

---

## 1. One-Time AWS Console Setup (OIDC + Billing Alert)

### A. Create a Billing Alert (Do This First)
AWS budget alerts notify you by email when estimated spend approaches a threshold (note: an AWS Budget alert is a notification, not a hard spending cap).
1. Open **AWS Console → Billing and Cost Management → Budgets → Create budget**.
2. Choose **Zero spend budget** (or **Monthly cost budget** with a `$5` limit) and add your email.

### B. Create GitHub OIDC Identity Provider
1. Open **AWS Console → IAM → Identity providers → Add provider**.
2. Select **OpenID Connect**:
   - **Provider URL:** `https://token.actions.githubusercontent.com`
   - **Audience:** `sts.amazonaws.com`
3. Click **Add provider** *(skip if `token.actions.githubusercontent.com` already exists in your account)*.

### C. Create IAM Deploy Role for GitHub Actions
1. Open **IAM → Roles → Create role → Web identity**.
2. Select **Identity provider:** `token.actions.githubusercontent.com`, **Audience:** `sts.amazonaws.com`.
3. Add a trust condition locking deployment strictly to your backend repository's `main` branch:
   - **Key:** `token.actions.githubusercontent.com:sub`
   - **Condition:** `StringEquals`
   - **Value:** `repo:Milan1508/samsung-health-ai-plus-backend:ref:refs/heads/main` *(update this if you rename the repo!)*.
4. Attach scoped permissions needed for SAM deployment (`CloudFormation`, `DynamoDB`, `S3`, `Lambda`, `APIGateway`, `Cognito`, `IAM` pass/role creation for this stack—or `PowerUserAccess` + `IAMFullAccess` during initial setup, then tighten).
5. Name the role **`github-actions-samsung-health-backend`** and copy its **Role ARN**.

### D. Add the Role ARN to GitHub
1. Open your GitHub repository → **Settings → Secrets and variables → Actions**.
2. Under **Secrets**, add:
   - `AWS_DEPLOY_ROLE_ARN` = the Role ARN copied above.

---

## 2. Deploy the `dev` Stack via GitHub Actions

1. Push to `main` (or go to **Actions → Deploy Phase 1 AWS Stack → Run workflow → `dev`**).
2. Check the **Print stack outputs** step in the workflow log and note these 5 values:
   - `ApiEndpoint`
   - `DynamoDBTableName` (`samsung-health-store-dev`)
   - `ImportStagingBucketName`
   - `CognitoUserPoolId`
   - `CognitoAppClientId`

---

## 3. Create Your Single Private Cognito User & Lock `AllowedCognitoSub`

1. Open **AWS Console → Cognito → User pools → `samsung-health-users-dev` → Users → Create user**.
2. Enter your email, choose **Mark email address as verified**, set a strong temporary password, and click **Create user**.
3. Sign in once (or set a permanent password via AWS CloudShell):
   ```bash
   aws cognito-idp admin-set-user-password \
     --region ap-south-1 \
     --user-pool-id <CognitoUserPoolId> \
     --username <your-email> \
     --password "<YourStrongPassword123!>" \
     --permanent
   ```
4. Copy your user's **`sub`** UUID from the Cognito user details page.
5. In GitHub → **Settings → Secrets and variables → Actions → Variables**, add:
   - `ALLOWED_COGNITO_SUB` = `<your-cognito-sub-uuid>`
   Re-run the **Deploy Phase 1 AWS Stack** workflow so only your Cognito `sub` is allowed.

---

## 4. Upload Your Full Samsung Health ZIP Once & Reconcile Counts

Use AWS CloudShell or a Python script with your Cognito `IdToken`/`AccessToken` (returned by `cognito-idp initiate-auth --auth-flow USER_PASSWORD_AUTH`):
1. Call `POST <ApiEndpoint>/api/v1/admin/imports/request-upload` with `Authorization: Bearer <token>` and JSON `{"filename": "samsunghealth_export.zip"}`.
2. `PUT` your local `.zip` bytes directly to the returned `presigned_url` with header `Content-Type: application/zip`.
3. Poll `GET <ApiEndpoint>/api/v1/admin/imports/<import_id>` until `status == "COMPLETED"`, then compare `record_counts` (`daily_biometrics`, `workouts`, `daily_cardio_stress`, `sleep_details_and_naps`, `user_health_goals`) against your local SQLite counts (`629`, `1672`, `520`, `497`, `4`).

---

## 5. Provisioned Resources & Rollback / Cleanup

**Resources created per environment (`dev` or `prod`):**
- `HealthStoreTable` (DynamoDB `PAY_PER_REQUEST`, `DeletionPolicy: Retain`)
- `ImportStagingBucket` (S3 private, 7-day auto-expiry on `imports/`)
- `HealthUserPool` + `HealthUserPoolClient` (Cognito)
- `HealthHttpApi` (API Gateway HTTP API)
- `HealthApiFunction` + `ZipImportFunction` (Python 3.12 Lambdas + CloudWatch Logs)

**Teardown (if you ever want to remove the stack):**
1. Empty `ImportStagingBucket` first.
2. Delete the CloudFormation stack `samsung-health-ai-plus-dev` in `ap-south-1` (DynamoDB `HealthStoreTable` has `DeletionPolicy: Retain`, so your health data is preserved unless you manually delete the table).
