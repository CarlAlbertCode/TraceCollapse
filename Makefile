.PHONY: check dev docker-up docker-down

check:
	bash scripts/dev-check.sh

dev: check
	@echo ""
	@echo "Next steps:"
	@echo "  docker compose up --build"
	@echo "  open http://127.0.0.1:5173"
	@echo ""
	@echo "If default ports are busy:"
	@echo "  BACKEND_PORT=8001 FRONTEND_PORT=5174 docker compose up --build"

docker-up:
	docker compose up

docker-down:
	docker compose down
