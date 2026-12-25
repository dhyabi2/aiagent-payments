"""
Network-free tests for the Nano (XNO) payment provider.

The NanoProvider verifies payments against the public Nano RPC by block hash.
These tests mock the RPC client (``_block_info``) so all on-chain verification
logic is exercised deterministically without network access.

Author: AI Agent Payments Team
Version: 0.0.1b1
"""

import os
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import patch

import pytest

from aiagent_payments.exceptions import (
    ConfigurationError,
    PaymentFailed,
    ProviderError,
    ValidationError,
)
from aiagent_payments.providers import create_payment_provider
from aiagent_payments.providers.nano import (
    RAW_PER_XNO,
    NanoProvider,
    account_from_link,
    raw_to_xno_str,
    xno_from_raw,
    xno_to_raw,
)
from aiagent_payments.storage import MemoryStorage

# A valid Nano address (correct length and checksum): the genesis account.
TEST_ADDRESS = "nano_3t6k35gi95xu6tergt6p69ck76ogmitsa8mnijtpxm9fkcm736xtoncuohr3"
# 64-hex placeholder block hash.
TEST_BLOCK = "a" * 64


@pytest.fixture
def provider():
    return NanoProvider(
        wallet_address=TEST_ADDRESS,
        rpc_url="https://example.invalid/rpc",  # never hit: RPC is mocked
        confirmations=1,
        storage=MemoryStorage(),
    )


@pytest.fixture(autouse=True)
def _force_dev_mode():
    """Ensure in-memory storage is allowed for tests."""
    os.environ["AIAgentPayments_Environment"] = "test"


def test_xno_from_raw():
    assert xno_from_raw(RAW_PER_XNO) == 1.0
    assert xno_from_raw(str(RAW_PER_XNO)) == 1.0
    assert xno_from_raw(5 * RAW_PER_XNO) == 5.0
    assert xno_from_raw(0) == 0.0


def test_xno_to_raw_is_exact():
    # 1.1 * 10**30 in binary floating point is 1100000000000000134463078006784.
    assert xno_to_raw(1.1) == 11 * 10**29
    assert xno_to_raw(0.3) == 3 * 10**29
    assert xno_to_raw("0.000001") == 10**24
    # A raw amount far above 2**53 survives both directions unchanged.
    raw = 1234567890123456789012345678901
    assert raw > 2**53
    assert xno_to_raw(Decimal("1.234567890123456789012345678901")) == raw
    assert xno_to_raw(raw_to_xno_str(raw)) == raw
    assert raw_to_xno_str(raw) == "1.234567890123456789012345678901"
    assert raw_to_xno_str(RAW_PER_XNO) == "1"
    with pytest.raises(ValidationError):
        xno_to_raw("0.0000000000000000000000000000001")
    with pytest.raises(ValidationError):
        xno_to_raw("abc")


def test_float_price_matches_exact_send(provider):
    """A 1.1 XNO payment of exactly 11 * 10**29 raw is accepted."""
    tx = provider.process_payment(
        user_id="u1", amount=1.1, currency="XNO", metadata={"block_hash": TEST_BLOCK}
    )
    assert tx.metadata["expected_raw"] == 11 * 10**29
    info = {
        "confirmed": "true",
        "subtype": "send",
        "amount": str(11 * 10**29),
        "contents": {"link_as_account": TEST_ADDRESS},
    }
    with patch.object(provider, "_block_info", return_value=info):
        assert provider.verify_payment(tx.id) is True


def test_account_from_link_against_real_mainnet_block():
    # Grounded against a real confirmed Nano mainnet send: the block whose link
    # (hex destination public key) decodes to this account, cross-checked via
    # a public Nano node RPC on 2026-09-23.
    link_hex = "37F95DA768CC0490F64EFC28CDD486407201EF230E9D266350D297DECB1AC520"
    expected = "nano_1fzsdpmpjm16k5u6xz3asqcaei5k19qk85nx6sjo3nnquu7jojb1qquato87"
    assert account_from_link(link_hex) == expected


def test_account_from_link_rejects_bad_length():
    with pytest.raises(ValueError):
        account_from_link("abcd")  # not 32 bytes


def test_capabilities(provider):
    caps = provider.get_capabilities()
    assert caps.supported_currencies == ["XNO"]
    assert caps.supports_refunds is False
    assert caps.supports_webhooks is False
    assert caps.supports_subscriptions is False


def test_validate_configuration_rejects_bad_address():
    with pytest.raises(ConfigurationError):
        NanoProvider(
            wallet_address="not_a_nano_address",
            storage=MemoryStorage(),
        )


def test_process_payment_requires_block_hash(provider):
    with pytest.raises(ValidationError):
        provider.process_payment(user_id="u1", amount=1.0, currency="XNO")


def test_process_payment_rejects_non_xno(provider):
    with pytest.raises(ValidationError):
        provider.process_payment(
            user_id="u1",
            amount=1.0,
            currency="USD",
            metadata={"block_hash": TEST_BLOCK},
        )


def test_process_payment_rejects_bad_block_hash(provider):
    with pytest.raises(ValidationError):
        provider.process_payment(
            user_id="u1",
            amount=1.0,
            currency="XNO",
            metadata={"block_hash": "xyz"},  # not 64 hex
        )


def test_process_and_verify_confirmed_send(provider):
    tx = provider.process_payment(
        user_id="u1",
        amount=2.0,
        currency="XNO",
        metadata={"block_hash": TEST_BLOCK},
    )
    assert tx.status == "pending"
    assert tx.payment_method == "nano"
    assert tx.metadata["expected_raw"] == 2 * RAW_PER_XNO

    # A confirmed send to the merchant's address with the exact raw amount.
    # Mirrors the real nano block_info shape: destination lives in
    # contents.link_as_account, not at the top level.
    info = {
        "confirmed": "true",
        "subtype": "send",
        "amount": str(2 * RAW_PER_XNO),
        "contents": {"link_as_account": TEST_ADDRESS},
    }
    with patch.object(provider, "_block_info", return_value=info) as bio:
        ok = provider.verify_payment(tx.id)
    bio.assert_called_once_with(TEST_BLOCK)
    assert ok is True

    refreshed = provider.storage.get_transaction(tx.id)
    assert refreshed.status == "completed"
    assert refreshed.completed_at is not None


def test_verify_wrong_destination(provider):
    tx = provider.process_payment(
        user_id="u1",
        amount=1.0,
        currency="XNO",
        metadata={"block_hash": TEST_BLOCK},
    )
    info = {
        "confirmed": "true",
        "subtype": "send",
        "amount": str(RAW_PER_XNO),
        "contents": {"link_as_account": "nano_1xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"},
    }
    with patch.object(provider, "_block_info", return_value=info):
        assert provider.verify_payment(tx.id) is False
    assert provider.storage.get_transaction(tx.id).status == "pending"


def test_verify_wrong_amount(provider):
    tx = provider.process_payment(
        user_id="u1",
        amount=1.0,
        currency="XNO",
        metadata={"block_hash": TEST_BLOCK},
    )
    info = {
        "confirmed": "true",
        "subtype": "send",
        "amount": str(2 * RAW_PER_XNO),  # 2 XNO, expected 1 XNO
        "contents": {"link_as_account": TEST_ADDRESS},
    }
    with patch.object(provider, "_block_info", return_value=info):
        assert provider.verify_payment(tx.id) is False


def test_verify_not_confirmed(provider):
    tx = provider.process_payment(
        user_id="u1",
        amount=1.0,
        currency="XNO",
        metadata={"block_hash": TEST_BLOCK},
    )
    info = {
        "confirmed": "false",
        "subtype": "send",
        "amount": str(RAW_PER_XNO),
        "contents": {"link_as_account": TEST_ADDRESS},
    }
    with patch.object(provider, "_block_info", return_value=info):
        assert provider.verify_payment(tx.id) is False


def test_verify_block_not_found(provider):
    tx = provider.process_payment(
        user_id="u1",
        amount=1.0,
        currency="XNO",
        metadata={"block_hash": TEST_BLOCK},
    )
    with patch.object(provider, "_block_info", return_value=None):
        assert provider.verify_payment(tx.id) is False


def test_verify_unknown_transaction(provider):
    assert provider.verify_payment("no-such-tx") is False


def test_refund_not_supported(provider):
    with pytest.raises(ProviderError):
        provider.refund_payment("anything")


def test_webhook_signature_not_supported(provider):
    with pytest.raises(ProviderError):
        provider.verify_webhook_signature("payload", None)


def test_create_checkout_session_returns_payee(provider):
    sess = provider.create_checkout_session(
        user_id="u1", plan={"price": 1.5}, success_url="https://ok", cancel_url="https://cancel"
    )
    assert sess["payee_address"] == TEST_ADDRESS
    assert sess["currency"] == "XNO"
    assert sess["amount"] == "1.5"


def test_get_payment_status(provider):
    tx = provider.process_payment(
        user_id="u1",
        amount=1.0,
        currency="XNO",
        metadata={"block_hash": TEST_BLOCK},
    )
    assert provider.get_payment_status(tx.id) == "pending"


def test_factory_creates_nano_provider():
    os.environ["AIAgentPayments_EnabledProviders"] = "mock,nano"
    prov = create_payment_provider("nano", wallet_address=TEST_ADDRESS, confirmations=1)
    assert type(prov).__name__ == "NanoProvider"


def _confirmed_send(raw):
    return {
        "confirmed": "true",
        "subtype": "send",
        "amount": str(raw),
        "contents": {"link_as_account": TEST_ADDRESS},
    }


def test_one_block_hash_settles_one_transaction(provider):
    # Recording is not settling: a retry or a second row for the same block may stay pending,
    # but once one transaction is completed by the block no other one can be.
    first = provider.process_payment(user_id="u1", amount=1.0, currency="XNO", metadata={"block_hash": TEST_BLOCK})
    twin = provider.process_payment(user_id="u2", amount=1.0, currency="XNO", metadata={"block_hash": TEST_BLOCK.upper()})
    with patch.object(provider, "_block_info", return_value=_confirmed_send(RAW_PER_XNO)):
        assert provider.verify_payment(first.id) is True
        assert provider.verify_payment(twin.id) is False
        assert provider.verify_payment(first.id) is True  # verifying again is harmless
    assert provider.storage.get_transaction(twin.id).status == "pending"
    with pytest.raises(ValidationError, match="already settled"):
        provider.process_payment(user_id="u3", amount=1.0, currency="XNO", metadata={"block_hash": TEST_BLOCK})


def test_a_copied_hash_in_a_pending_row_does_not_lock_out_the_payer(provider):
    # Anyone can read a block hash off the ledger and record it first, with any amount.
    squatter = provider.process_payment(user_id="x", amount=5.0, currency="XNO", metadata={"block_hash": TEST_BLOCK})
    payer = provider.process_payment(user_id="u1", amount=1.0, currency="XNO", metadata={"block_hash": TEST_BLOCK})
    with patch.object(provider, "_block_info", return_value=_confirmed_send(RAW_PER_XNO)):
        assert provider.verify_payment(squatter.id) is False  # wrong amount
        assert provider.verify_payment(payer.id) is True


def test_one_block_hash_settles_one_transaction_with_database_storage(tmp_path):
    from aiagent_payments.storage import DatabaseStorage

    provider = NanoProvider(
        wallet_address=TEST_ADDRESS,
        rpc_url="https://example.invalid/rpc",
        confirmations=1,
        storage=DatabaseStorage(str(tmp_path / "payments.db")),
    )
    first = provider.process_payment(user_id="u1", amount=1.0, currency="XNO", metadata={"block_hash": TEST_BLOCK})
    twin = provider.process_payment(user_id="u2", amount=1.0, currency="XNO", metadata={"block_hash": TEST_BLOCK})
    with patch.object(provider, "_block_info", return_value=_confirmed_send(RAW_PER_XNO)):
        assert provider.verify_payment(first.id) is True
        assert provider.verify_payment(twin.id) is False
    with pytest.raises(ValidationError, match="already settled"):
        provider.process_payment(user_id="u3", amount=1.0, currency="XNO", metadata={"block_hash": TEST_BLOCK})
