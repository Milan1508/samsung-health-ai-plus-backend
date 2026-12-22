.PHONY: build-HealthApiFunction build-ZipImportFunction build-HealthAiFunction

define BUILD_SHARED_LAMBDA
	python -m pip install --no-cache-dir -r cloud/requirements-lambda.txt -t "$(ARTIFACTS_DIR)"
	mkdir -p "$(ARTIFACTS_DIR)/cloud" "$(ARTIFACTS_DIR)/repository" "$(ARTIFACTS_DIR)/scripts" "$(ARTIFACTS_DIR)/mcp_server"
	cp cloud/__init__.py "$(ARTIFACTS_DIR)/cloud/" 2>/dev/null || touch "$(ARTIFACTS_DIR)/cloud/__init__.py"
	cp cloud/auth.py cloud/api_lambda.py cloud/zip_import_handler.py "$(ARTIFACTS_DIR)/cloud/"
	cp repository/__init__.py repository/base.py repository/sqlite_repo.py repository/dynamodb_repo.py "$(ARTIFACTS_DIR)/repository/"
	touch "$(ARTIFACTS_DIR)/scripts/__init__.py"
	cp scripts/ingest_samsung_export.py "$(ARTIFACTS_DIR)/scripts/"
	touch "$(ARTIFACTS_DIR)/mcp_server/__init__.py"
	cp mcp_server/schemas.py "$(ARTIFACTS_DIR)/mcp_server/"
endef

build-HealthApiFunction:
	$(BUILD_SHARED_LAMBDA)

build-ZipImportFunction:
	$(BUILD_SHARED_LAMBDA)

build-HealthAiFunction:
	python -m pip install --no-cache-dir -r cloud/requirements-ai-lite.txt -t "$(ARTIFACTS_DIR)"
	mkdir -p "$(ARTIFACTS_DIR)/agent" "$(ARTIFACTS_DIR)/cloud" "$(ARTIFACTS_DIR)/guardrails" "$(ARTIFACTS_DIR)/mcp_server" "$(ARTIFACTS_DIR)/rag" "$(ARTIFACTS_DIR)/repository" "$(ARTIFACTS_DIR)/data/knowledge_base"
	cp agent/*.py "$(ARTIFACTS_DIR)/agent/"
	cp cloud/__init__.py "$(ARTIFACTS_DIR)/cloud/" 2>/dev/null || touch "$(ARTIFACTS_DIR)/cloud/__init__.py"
	cp cloud/auth.py cloud/ai_lambda.py "$(ARTIFACTS_DIR)/cloud/"
	cp guardrails/*.py "$(ARTIFACTS_DIR)/guardrails/"
	cp mcp_server/*.py "$(ARTIFACTS_DIR)/mcp_server/"
	cp rag/*.py "$(ARTIFACTS_DIR)/rag/"
	cp repository/__init__.py repository/base.py repository/sqlite_repo.py repository/dynamodb_repo.py "$(ARTIFACTS_DIR)/repository/"
	cp data/knowledge_base/*.md "$(ARTIFACTS_DIR)/data/knowledge_base/"
	find "$(ARTIFACTS_DIR)" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	du -sh "$(ARTIFACTS_DIR)" || true
