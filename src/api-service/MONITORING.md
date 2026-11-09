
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

Status: Cloud Logging verification pending deployment.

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
