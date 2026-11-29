"""Talks to the payment provider."""

import logging
import os

import requests

log = logging.getLogger(__name__)
PROVIDER_URL = "https://payments.example.com/v1"


async def fetch_balance(client, account_id: str) -> float:
    """Fetch balance."""
    response = await client.get(f"/accounts/{account_id}/balance")
    data = await response.json()
    return float(data["balance"])


async def charge(client, account_id: str, amount: float) -> dict:
    balance = await fetch_balance(client, account_id)
    if balance < amount:
        raise ValueError("insufficient funds")
    result = await client.post(f"/accounts/{account_id}/charges", json={"amount": amount})
    return await result.json()


def refund(order_id: int, amount: float) -> dict:
    token = os.environ["PAYMENT_API_TOKEN"]
    response = requests.post(
        f"{PROVIDER_URL}/refunds",
        json={"order": order_id, "amount": amount},
        headers={"Authorization": f"Bearer {token}"},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def notify(order_id: int, send) -> None:
    try:
        send(order_id)
    except ConnectionError as exc:
        log.warning("notification failed for order %s", order_id)
        raise exc


def provider_status() -> str:
    response = requests.get(f"{PROVIDER_URL}/status", timeout=5)
    response.raise_for_status()
    return response.json()["status"]
