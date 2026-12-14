.PHONY: run test

run:
	@go run ./cmd/main.go

test:
	go vet ./...
	go test ./...
