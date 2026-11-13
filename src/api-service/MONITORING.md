
# PalmPal — API Monitoring

## 1. Overview

PalmPal uses FastAPI middleware to monitor incoming HTTP requests and API responses.

The monitoring implementation provides:

- HTTP request logging
- Response status tracking
- Request latency measurement
- Unique request IDs
- Exception logging for unhandled API errors

Logs are written to standard output and standard error, making them accessible through Docker Compose and compatible with cloud logging platforms.

## 2. Monitoring Implementation

Monitoring is implemented in:

`src/api-service/backend.py`

The HTTP middleware records the following information:

| Field | Description |
|---|---|
| request_id | Unique UUID assigned to each request |
| method | HTTP method (GET, POST, etc.) |
| path | Requested API endpoint |
| status | HTTP response status code |
| duration_ms | Request processing time in milliseconds |

Each successful middleware execution also adds an `X-Request-ID` response header.

Unhandled exceptions are logged using `logger.exception()`, which includes a stack trace.

## 3. Local Setup

From the project root directory, create a local environment configuration:

```bash
cp .env.example .env
```

Start the API service using Docker Compose:

```bash
docker compose up -d --build --no-deps api-service
```

By default, the API is exposed on port 8000.

If port 8000 is already in use, configure a different host port, such as 8001, while keeping the container port at 8000.

## 4. Viewing Logs

View the latest API logs:

```bash
docker compose logs --tail=30 api-service
```

Follow logs continuously:

```bash
docker compose logs -f api-service
```

Example log entry:

```text
INFO palmpal.api request_id=<uuid> method=GET path=/health status=200 duration_ms=2.86
```

## 5. Monitoring Verification

The following checks were performed locally on November 9, 2026.

### Test 1 — Health Check

Request:

```bash
curl -i http://localhost:8001/health
```

Observed response:

```http
HTTP/1.1 200 OK
content-type: application/json
x-request-id: b69f06dc-8030-4e08-9bfe-86de075f4fee
```

Response body:

```json
{"status":"ok","mode":"vision-integration"}
```

Result: PASSED.

The API returned HTTP 200 and included the request ID header.

### Test 2 — Request Latency Logging

Observed log:

```text
method=GET path=/health status=200 duration_ms=2.86
```

Result: PASSED.

The middleware successfully recorded the endpoint, HTTP status, and response duration.

### Test 3 — Invalid Request Tracking

Request:

```bash
curl -i -X POST http://localhost:8001/api/identify \
  -H "Content-Type: application/json" \
  -d '{}'
```

Observed log:

```text
method=POST path=/api/identify status=422 duration_ms=57.15
```

Result: PASSED.

The API rejected the invalid request with HTTP 422, and the middleware recorded the response.

Note: This verifies validation-error logging, not unhandled exception logging.

## 6. Cloud Logging Integration

The current monitoring implementation uses Python's standard logging library.

When the API is deployed to a supported Google Cloud environment, such as Cloud Run, application logs written to standard output and standard error can be collected by Google Cloud Logging.

Cloud verification steps:

1. Deploy the API service.
2. Open Google Cloud Console.
3. Navigate to Logging > Logs Explorer.
4. Filter logs for the deployed API service.
5. Send requests to the deployed API.
6. Verify request status, latency, and request ID entries.

Status: Cloud Logging verified on the deployed Cloud Run service (November 12, 2026) — see
[Production Monitoring — Google Cloud Run](#production-monitoring--google-cloud-run) below.

## 7. Monitoring Limitations

- Local HTTP request logging has been verified.
- HTTP 422 validation-error logging has been verified.
- Unhandled exception logging has been implemented but not yet tested.
- Cloud Logging integration has not yet been verified.
- No alerting rules or monitoring dashboards have been configured.

## 8. Next Steps

- Verify logging after cloud deployment.
- Test exception logging.
- Add automated API tests.
- Document the deployed API URL and usage examples.


## Production Monitoring — Google Cloud Run

### Deployment Environment
- Google Cloud project ID: `palmpal-514210`
- Cloud Run service: `palmpal`
- Region: `us-central1`
- Application URL: https://palmpal-wfabokkqhq-uc.a.run.app/
- Monitoring platform: Google Cloud Logging (Logs Explorer)

### How to Access Production Logs
1. Open https://console.cloud.google.com/logs/query?project=palmpal-514210
2. Select the PalmPal project.
3. Set the time range (for example, Last 1 day).
4. Enter a Logs Explorer query and click Run query.

### All Cloud Run Logs
```text
resource.type="cloud_run_revision"
resource.labels.service_name="palmpal"
```

### Vision Backend Container Logs
```text
resource.type="cloud_run_revision"
resource.labels.service_name="palmpal"
labels.container_name="backend"
```

### HTTP Request Logs
```text
resource.type="cloud_run_revision"
logName="projects/palmpal-514210/logs/run.googleapis.com%2Frequests"
```

### HTTP Server Errors
```text
resource.type="cloud_run_revision"
httpRequest.status>=500
```

### What Is Monitored
- Cloud Run HTTP request status codes, methods, and latency.
- Application output through stdout and stderr.
- Container startup, shutdown, and health-check events.
- HTTP server errors when present in Cloud Run request logs.

### Production Verification — November 12, 2026
During a 24-hour observation window, Logs Explorer returned:
- 631 HTTP request log entries.
- 407 stdout log entries.
- 350 stderr log entries.
- 80 system log entries.
- 167 log entries attributed to the backend container.

An inspected HTTP request returned status 200 with a latency of approximately 32.99 ms. This request served a frontend JavaScript asset, not a model prediction.

### Monitoring Scope and Verification Notes

Google Cloud Logging is enabled and operational for the deployed PalmPal Cloud Run service. Production verification confirmed access to HTTP request logs, response status codes, latency measurements, application output, and container lifecycle events.

Custom FastAPI request tracing (`request_id` and `duration_ms`) was implemented and tested locally; however, its availability in the deployed environment has not yet been verified.

Cloud Run provides the basic production logging and performance visibility required for this milestone.


### Summary
Google Cloud Logging is operational for the deployed PalmPal Cloud Run service. Request metadata, response latency, application output, and container lifecycle events are accessible through Logs Explorer. This provides basic production logging, while custom API tracing and internal model-service observability remain unverified.

