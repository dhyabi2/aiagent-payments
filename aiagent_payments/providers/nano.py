"""
Nano (XNO) payment provider.

A receive-only, keyless payment rail for Nano (XNO), the feeless digital
currency. Unlike USDT (gas fees) and Stripe/PayPal (network fees), Nano
settles with zero network fees in about a second, with no account, no API key
and no bridge.

Key properties:
- Keyless: on-chain verification uses the public Nano RPC and needs no API key
  or merchant credential. The merchant just publishes a Nano address.
- Receive-only: funds move one way (agent -> merchant). Nano has no native
  pull/refund, so refunds, webhooks and subscriptions are not supported (the
  merchant can send XNO back manually off-rail).
- Verification is by block hash: the agent's send block (64 hex chars) is
  checked against the network and, once it is confirmed and its amount and
  destination match, the payment is credited.

Author: AI Agent Payments Team
Version: 0.0.1b1
"""

import logging
import threading
import uuid
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
from typing import Any, Dict, Optional

import requests

from ..exceptions import (
    ConfigurationError,
    PaymentFailed,
    ProviderError,
    ValidationError,
)
from ..models import PaymentTransaction
from .base import PaymentProvider, ProviderCapabilities

logger = logging.getLogger(__name__)

# Public Nano RPC endpoints (no API key required). Chosen for reachability and
# load-balancing; a self-hosted node can be passed as rpc_url instead.
DEFAULT_RPC = "https://rainstorm.city/api"
FALLBACK_RPCS = ["https://nanoslo.0x.no/proxy", "https://node.somenano.com/proxy"]

# Nano amount precision: 1 XNO = 10^30 raw. Raw is the smallest unit.
RAW_PER_XNO = 10**30

NANO_ADDRESS_PREFIX = "nano_"

# Nano's base32-like alphabet (32 chars, no 0, 2, l, v). Encodes 5 bits/char.
NANO_ALPHABET = "13456789abcdefghijkmnopqrstuwxyz"


def account_from_link(link_hex: str) -> str:
    """
    Decode a Nano send-block ``link`` (the 32-byte destination public key, hex)
    into a full ``nano_...`` account address, computing the address checksum.

    Mirrors Nano's own address encoding: the 256-bit key is padded to 260 bits
    and base32-encoded to 52 chars; the 8-char checksum is blake2b-40 of the
    key, byte-swapped, then base32-encoded.
    """
    import hashlib

    key = bytes.fromhex(link_hex)
    if len(key) != 32:
        raise ValueError(f"link must be 32 bytes, got {len(key)}")

    def b32_encode(data: bytes, pad: int) -> str:
        value = 0
        for byte in data:
            value = (value << 8) | byte
        out = []
        while value:
            out.append(NANO_ALPHABET[value & 31])
            value >>= 5
        return "".join(reversed(out)).rjust(pad, NANO_ALPHABET[0])

    key_str = b32_encode(key, 52)

    # Checksum: blake2b with a 5-byte digest over the key, byte-swapped, then
    # base32-encoded to the trailing 8 chars.
    digest = hashlib.blake2b(key, digest_size=5).digest()
    checksum = b32_encode(digest[::-1], 8)

    return NANO_ADDRESS_PREFIX + key_str + checksum


def xno_from_raw(raw) -> float:
    """Convert a Nano raw amount string/int to an XNO float (display only).

    A float keeps about 16 significant digits, so never compare or store this
    value; compare raw integers (see ``xno_to_raw``).
    """
    return float(raw) / RAW_PER_XNO


def xno_to_raw(amount) -> int:
    """Convert an XNO amount (int, float, str or Decimal) to exact raw.

    The amount goes through its decimal text (``str(1.1)`` is ``"1.1"``), not
    through ``amount * 10**30`` in binary floating point, which turns 1.1 XNO
    into 1100000000000000134463078006784 raw. A Decimal context with room for
    the full 39-digit raw range is used, because the default 28-digit context
    would round amounts such as 1.234567890123456789012345678901 XNO.
    Amounts finer than 1 raw are refused rather than rounded.
    """
    if isinstance(amount, bool):
        raise ValidationError("Nano amount must be a number", field="amount", value=amount)
    try:
        value = Decimal(str(amount).strip())
    except (InvalidOperation, ValueError) as e:
        raise ValidationError(f"Invalid Nano amount: {amount!r}", field="amount", value=amount) from e
    if not value.is_finite() or value < 0:
        raise ValidationError(f"Invalid Nano amount: {amount!r}", field="amount", value=amount)
    with localcontext() as ctx:
        ctx.prec = 80
        raw = value * RAW_PER_XNO
        if raw != raw.to_integral_value():
            raise ValidationError(
                f"Nano amount {amount!r} is finer than 1 raw (10^-30 XNO)", field="amount", value=amount
            )
        return int(raw)


def raw_to_xno_str(raw) -> str:
    """Exact decimal XNO text for a raw amount (no float), e.g. 10**30 -> "1"."""
    whole, frac = divmod(int(raw), RAW_PER_XNO)
    text = str(frac).rjust(30, "0").rstrip("0")
    return f"{whole}.{text}" if text else str(whole)


class NanoProvider(PaymentProvider):
    """
    Receive-only Nano (XNO) payment provider with keyless on-chain verification.

    **Configuration:**
    - wallet_address: your Nano address (starts with ``nano_``) that receives
      payments (required)
    - rpc_url: public Nano RPC endpoint (default: https://rainstorm.city/api)
    - confirmations: number of confirmations to require (default 1)

    **Payment flow:**
    1. ``process_payment(user_id, amount, currency="XNO", metadata={\"block_hash\": ...})``
       records an expected send. ``metadata[\"block_hash\"]`` is the buyer's
       64-hex send-block hash (required).
    2. ``verify_payment(transaction_id)`` asks the network whether that block is
       confirmed and settles it if the amount and destination match.

    Since verification is keyless (public RPC) and receive-only, this provider
    introduces no API key and no gas/network fee on either the customer or the
    merchant side.
    """

    def __init__(
        self,
        wallet_address: str,
        rpc_url: Optional[str] = None,
        confirmations: int = 1,
        request_timeout: float = 30.0,
        storage: Any = None,
    ):
        self.wallet_address = self._normalize_nano_address(wallet_address)
        self.rpc_url = rpc_url or DEFAULT_RPC
        self.confirmations = max(1, int(confirmations))
        self.request_timeout = request_timeout
        self._session = requests.Session()

        # Storage backend (persistent recommended for production)
        self.storage = storage
        if self.storage is None:
            from ..storage.memory import MemoryStorage

            self.storage = MemoryStorage()
            if not self._is_dev_mode():
                raise ConfigurationError(
                    "In-memory storage not allowed in production mode. "
                    "Use DatabaseStorage or FileStorage for production deployments."
                )
            logger.warning("Using in-memory storage. Transaction data will be lost on restart.")
        self._validate_storage()

        self.transactions: dict[str, PaymentTransaction] = {}
        self.transactions_lock = threading.Lock()
        self._record_lock = threading.Lock()

        super().__init__("NanoProvider")

        logger.info(
            "NanoProvider initialized for %s (confirmations: %s, rpc: %s, storage: %s)",
            self.wallet_address,
            self.confirmations,
            self.rpc_url,
            type(self.storage).__name__,
        )

    # ------------------------------------------------------------------ #
    # Base-class contract
    # ------------------------------------------------------------------ #

    def _get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_refunds=False,  # Nano is receive-only; no native pull
            supports_webhooks=False,  # We poll the RPC instead
            supports_partial_refunds=False,
            supports_subscriptions=False,
            supports_metadata=True,
            supported_currencies=["XNO"],
            min_amount=0.000001,  # smallest meaningful XNO amount
            max_amount=1000000.0,
            processing_time_seconds=1.0,  # Nano finality ~1s
        )

    def _validate_configuration(self) -> None:
        if not self.wallet_address:
            raise ConfigurationError("wallet_address is required for NanoProvider")
        self._normalize_nano_address(self.wallet_address)

    def _perform_health_check(self) -> None:
        if not self._rpc_healthy():
            raise ProviderError("Nano RPC is not reachable/healthy", provider="nano")

    def _validate_storage(self) -> None:
        required = ["save_transaction", "get_transaction", "list_transactions"]
        missing = [m for m in required if not hasattr(self.storage, m)]
        if missing:
            raise ConfigurationError(f"Storage backend {type(self.storage).__name__} must implement {missing}")

    # ------------------------------------------------------------------ #
    # Nano helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _normalize_nano_address(address: str) -> str:
        if not address or not isinstance(address, str):
            raise ConfigurationError("wallet_address must be a non-empty string")
        address = address.strip()
        if not address.startswith(NANO_ADDRESS_PREFIX):
            raise ConfigurationError(f"Invalid Nano address: {address}. " f"Nano addresses start with '{NANO_ADDRESS_PREFIX}'.")
        # 64 chars after the prefix, hex with the first nibble as a check byte ->
        # 65 total chars after prefix in practice; accept common forms.
        if len(address) < len(NANO_ADDRESS_PREFIX) + 59:
            raise ConfigurationError(f"Invalid Nano address length: {address}")
        return address

    @staticmethod
    def _validate_block_hash(block_hash: str) -> str:
        if not block_hash or not isinstance(block_hash, str):
            raise ValidationError(
                "block_hash is required in metadata and must be a 64-hex string",
                field="block_hash",
                value=block_hash,
            )
        block_hash = block_hash.strip()
        if len(block_hash) != 64 or not all(c in "0123456789abcdef" for c in block_hash.lower()):
            raise ValidationError(
                "block_hash must be exactly 64 hexadecimal characters",
                field="block_hash",
                value=block_hash,
            )
        return block_hash.lower()

    def _rpc_healthy(self) -> bool:
        try:
            resp = self._session.post(
                self.rpc_url,
                json={"action": "node_version"},
                timeout=self.request_timeout,
            )
            return resp.status_code == 200 and resp.json().get("node_version")
        except Exception as e:  # pragma: no cover - network
            logger.warning("Nano RPC health check failed: %s", e)
            return False

    def _block_info(self, block_hash: str) -> Optional[Dict[str, Any]]:
        """
        Fetch block_info for a block hash from the public Nano RPC.

        Returns a dict, or None when the block is not found. Raises ProviderError
        on transport errors so callers can distinguish 'not found' from 'rpc down'.
        """
        payload = {"action": "block_info", "json_block": "true", "hash": block_hash}
        last_error = None
        for rpc in [self.rpc_url, *FALLBACK_RPCS]:
            if rpc in {self.rpc_url} and rpc != self.rpc_url:
                pass
            try:
                resp = self._session.post(rpc, json=payload, timeout=self.request_timeout)
                body = resp.json()
                if "error" in body:
                    # "Block not found" is an honest negative, not an error.
                    logger.debug("Nano block_info for %s: %s", block_hash, body["error"])
                    return None
                return body
            except Exception as e:  # pragma: no cover - network
                last_error = e
                logger.warning("Nano RPC %s failed for block_info: %s", rpc, e)
                continue
        # Try only the configured RPC once more before giving up.
        if last_error is not None:
            try:
                resp = self._session.post(self.rpc_url, json=payload, timeout=self.request_timeout)
                body = resp.json()
                if "error" in body:
                    return None
                return body
            except Exception as e:
                raise ProviderError(f"Nano RPC error: {e}", provider="nano")
        raise ProviderError("Nano RPC unreachable", provider="nano")

    def _is_send_confirmed(self, info: Dict[str, Any], expected_raw: int, expected_to: str) -> bool:
        """True when a confirmed send block matches amount and destination."""
        if not info:
            return False
        if str(info.get("confirmed", "false")).lower() != "true":
            return False
        if str(info.get("subtype", "")).lower() != "send":
            return False
        # Destination check. On real Nano send blocks the recipient is in the
        # block contents (link_as_account human form, or link hex form), not at
        # the top level. Accept both, and both account and hex forms.
        contents = info.get("contents") or {}
        dest = info.get("destination") or contents.get("link_as_account") or contents.get("link") or ""
        expected_lower = expected_to.lower()
        if dest.lower() != expected_lower:
            if contents.get("link") and expected_to.startswith(NANO_ADDRESS_PREFIX):
                # Dest fell back to the hex link; decode to an account to compare.
                try:
                    hex_link = contents["link"]
                    decoded = account_from_link(hex_link)
                    if decoded.lower() != expected_lower:
                        logger.debug("Nano send to %s does not match expected %s", dest, expected_to)
                        return False
                except Exception:
                    logger.debug("Nano send to %s does not match expected %s", dest, expected_to)
                    return False
            else:
                logger.debug("Nano send to %s does not match expected %s", dest, expected_to)
                return False
        try:
            actual_raw = int(info.get("amount", 0))
        except (TypeError, ValueError):
            return False
        return actual_raw == expected_raw

    def _expected_raw(self, amount: float) -> int:
        """Convert an XNO amount to the exact raw a payer sends (see ``xno_to_raw``)."""
        return xno_to_raw(amount)

    def _settled_by(self, block_hash: str, exclude_id: Optional[str] = None) -> Optional[str]:
        """Id of a COMPLETED Nano transaction that was settled by ``block_hash``, or None.

        A send block's hash is public once it is on the ledger, so without this
        check one confirmed payment could complete any number of transactions
        for the same amount (the buyer's own, or anyone's who copies the hash).
        Only a completed transaction holds its block: a pending one may be
        recorded again (a retry, or a wrong amount corrected), so a stranger who
        copies the hash into a pending row cannot lock the real payer out.
        """
        for tx in self.storage.list_transactions(status="completed"):
            if tx.id == exclude_id or getattr(tx, "payment_method", None) != "nano":
                continue
            if str((tx.metadata or {}).get("block_hash", "")).lower() == block_hash:
                return tx.id
        return None

    def _save_with(self, transaction: PaymentTransaction, update: bool = False) -> PaymentTransaction:
        # An existing row is updated: DatabaseStorage.save_transaction INSERTs and refuses a known id.
        if update and hasattr(self.storage, "update_transaction"):
            self.storage.update_transaction(transaction)
        else:
            self.storage.save_transaction(transaction)
        saved = self.storage.get_transaction(transaction.id)
        if not saved:
            raise ProviderError(f"Failed to persist transaction {transaction.id}", provider="nano")
        with self.transactions_lock:
            self.transactions[transaction.id] = saved
        return saved

    # ------------------------------------------------------------------ #
    # PaymentProvider interface
    # ------------------------------------------------------------------ #

    def process_payment(
        self,
        user_id: str,
        amount: float,
        currency: str = "XNO",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PaymentTransaction:
        """
        Record an expected Nano (XNO) payment.

        The buyer pays the merchant's Nano address off-rail; ``metadata`` must
        carry ``block_hash`` (the buyer's 64-hex send block) so that
        ``verify_payment`` can confirm it on-chain.

        Raises:
            ValidationError: if parameters are invalid or block_hash is missing
            PaymentFailed: on processing failure
        """
        self.validate_payment_parameters(user_id, amount, currency, metadata)
        if currency != "XNO":
            raise ValidationError(
                f"NanoProvider only supports currency XNO, got {currency}",
                field="currency",
                value=currency,
            )
        metadata = dict(metadata or {})
        block_hash = self._validate_block_hash(metadata.get("block_hash"))

        transaction_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        expected_raw = self._expected_raw(amount)

        transaction = PaymentTransaction(
            id=transaction_id,
            user_id=user_id,
            amount=amount,
            currency="XNO",
            payment_method="nano",
            status="pending",
            created_at=now,
            completed_at=None,
            metadata={
                **(metadata or {}),
                "block_hash": block_hash,
                "expected_raw": expected_raw,
                "wallet_address": self.wallet_address,
                "confirmations": self.confirmations,
            },
        )

        with self._record_lock:
            holder = self._settled_by(block_hash)
            if holder:
                raise ValidationError(
                    f"block_hash already settled transaction {holder}; one send block pays one transaction",
                    field="block_hash",
                    value=block_hash,
                )
            try:
                return self._save_with(transaction)
            except Exception as e:
                raise PaymentFailed(f"Payment processing failed: {e}", provider_error="nano")

    def verify_payment(self, transaction_id: str) -> bool:
        """
        Verify a Nano payment on-chain.

        Fetches ``block_info`` for the recorded block hash; when the block is a
        confirmed send to the merchant address with the expected raw amount, the
        transaction is marked completed and True is returned.

        Raises:
            ValidationError: if transaction_id is invalid
            ProviderError: if verification fails due to provider issues
        """
        if not transaction_id or not isinstance(transaction_id, str):
            raise ValidationError(
                "transaction_id is required and must be a non-empty string",
                field="transaction_id",
                value=transaction_id,
            )

        transaction = self.storage.get_transaction(transaction_id)
        if not transaction:
            logger.warning("Nano transaction not found: %s", transaction_id)
            return False

        if transaction.status == "completed":
            return True

        block_hash = transaction.metadata.get("block_hash")
        expected_raw = int(transaction.metadata.get("expected_raw", 0))
        if not block_hash or expected_raw <= 0:
            logger.error("Missing block_hash/expected_raw for %s", transaction_id)
            return False

        try:
            info = self._block_info(block_hash)
        except ProviderError as e:
            raise e

        if self._is_send_confirmed(info, expected_raw, self.wallet_address):
            # Check and complete under one lock, so two pending transactions for the
            # same block cannot both settle (the lock covers this process; storage
            # shared by several processes needs its own unique constraint).
            with self._record_lock:
                current = self.storage.get_transaction(transaction_id) or transaction
                if current.status == "completed":
                    return True
                settled = self._settled_by(str(block_hash).lower(), exclude_id=transaction_id)
                if settled:
                    logger.warning("Nano block %s already settled transaction %s", block_hash, settled)
                    return False
                current.status = "completed"
                current.completed_at = datetime.now(timezone.utc)
                current.metadata.update(
                    {
                        "verified_at": datetime.now(timezone.utc).isoformat(),
                        "confirmed": True,
                        "actual_raw": info.get("amount"),
                    }
                )
                self._save_with(current, update=True)
            logger.info("Nano payment confirmed: %s", transaction_id)
            return True

        logger.info("No confirmed Nano send found for %s", transaction_id)
        return False

    def refund_payment(self, transaction_id: str, amount: Optional[float] = None) -> Any:
        raise ProviderError(
            "Nano is receive-only: no native refund. Send XNO back off-rail to refund.",
            provider="nano",
        )

    def get_payment_status(self, transaction_id: str) -> str:
        if not transaction_id or not isinstance(transaction_id, str):
            raise ValidationError("transaction_id must be a non-empty string")
        transaction = self.storage.get_transaction(transaction_id)
        if not transaction:
            raise ProviderError(f"Transaction {transaction_id} not found", provider="nano")
        return transaction.status

    def verify_webhook_signature(self, payload: str, headers: Any) -> bool:
        # Nano has no webhooks; we poll the public RPC instead.
        raise ProviderError("NanoProvider does not use webhooks", provider="nano")

    def create_checkout_session(
        self,
        user_id: str,
        plan: Any,
        success_url: str,
        cancel_url: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """
        Create a checkout session for a Nano payment.

        A Nano 'checkout' is simply paying the merchant's address. This returns a
        session containing the payee Nano address and the amount to send.
        """
        price = getattr(plan, "price", 0)
        if isinstance(plan, dict):
            price = plan.get("price", 0)
        session_id = f"nano_session_{uuid.uuid4().hex[:8]}"
        return {
            "session_id": session_id,
            "checkout_url": success_url,
            "payee_address": self.wallet_address,
            "amount": raw_to_xno_str(xno_to_raw(price)),
            "currency": "XNO",
        }

    def health_check(self) -> bool:
        return self._rpc_healthy()
