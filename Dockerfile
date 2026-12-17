FROM python:3.12-slim

WORKDIR /app
COPY . /app

# no dependencies for the default run; uncomment if you switch the LLM step on
# RUN pip install --no-cache-dir anthropic

RUN python -m solution index --tickets data/tickets/past_tickets.json

ENTRYPOINT ["python", "-m", "solution"]
CMD ["--help"]
