.PHONY: run run-py test

run:
	@go run ./cmd/main.go

test:
	go vet ./...
	go test ./...

run-py:
	@cd py && uv run main.py
