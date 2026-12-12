$ErrorActionPreference = "Stop"
docker build -t cocomply-local:latest .
if ($LASTEXITCODE -ne 0) { throw "Docker image build failed with exit code $LASTEXITCODE" }
