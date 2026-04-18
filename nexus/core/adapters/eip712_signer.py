"""EIP-712 typed-data signing for Hyperliquid on-chain order submission.

Hyperliquid uses EIP-712 structured data for order authentication.
This module handles:
- Domain separator construction (Hyperliquid L1 chain)
- Order action type hashing (place, cancel, transfer, withdraw)
- Deterministic signature via eth_account
- Nonce management
- Vault delegation signatures

Reference: Hyperliquid docs — https://hyperliquid.gitbook.io/hyperliquid-docs/
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)

# Hyperliquid chain IDs
CHAIN_IDS = {
    "mainnet": 42161,   # Arbitrum One
    "testnet": 421614,  # Arbitrum Sepolia
}

# EIP-712 domain for Hyperliquid exchange
DOMAIN_TYPES = {
    "EIP712Domain": [
        {"name": "name", "type": "string"},
        {"name": "version", "type": "string"},
        {"name": "chainId", "type": "uint256"},
        {"name": "verifyingContract", "type": "address"},
    ],
}

# Hyperliquid action types
ACTION_TYPES = {
    "Order": [
        {"name": "asset", "type": "uint32"},
        {"name": "isBuy", "type": "bool"},
        {"name": "limitPx", "type": "uint64"},
        {"name": "sz", "type": "uint64"},
        {"name": "reduceOnly", "type": "bool"},
        {"name": "nonce", "type": "uint64"},
    ],
    "Cancel": [
        {"name": "asset", "type": "uint32"},
        {"name": "oid", "type": "uint64"},
    ],
    "Transfer": [
        {"name": "destination", "type": "address"},
        {"name": "amount", "type": "uint64"},
        {"name": "nonce", "type": "uint64"},
    ],
    "Withdraw": [
        {"name": "destination", "type": "address"},
        {"name": "amount", "type": "uint64"},
        {"name": "nonce", "type": "uint64"},
    ],
    "VaultTransfer": [
        {"name": "vault", "type": "address"},
        {"name": "amount", "type": "uint64"},
        {"name": "isDeposit", "type": "bool"},
        {"name": "nonce", "type": "uint64"},
    ],
}


@dataclass
class SignedAction:
    """A signed EIP-712 action ready for submission."""
    action: dict[str, Any]
    signature: str
    nonce: int
    wallet_address: str


class EIP712Signer:
    """
    EIP-712 typed-data signer for Hyperliquid.

    Usage:
        signer = EIP712Signer(private_key="0x...")
        signed = signer.sign_order(
            asset_index=3,  # ETH-PERP
            is_buy=True,
            size=0.1,
            price=3000.0,
        )
        # Submit signed.action with signed.signature to Hyperliquid
    """

    def __init__(
        self,
        private_key: str = "",
        network: str = "mainnet",
    ) -> None:
        cfg = get_settings()
        self._private_key = private_key or cfg.hyperliquid_secret
        self._network = network or cfg.hyperliquid_network
        self._chain_id = CHAIN_IDS.get(self._network, CHAIN_IDS["mainnet"])
        self._nonce_counter = int(time.time() * 1000)
        self._wallet_address = ""

        # Domain separator
        self._domain = {
            "name": "Exchange",
            "version": "1",
            "chainId": self._chain_id,
            "verifyingContract": "0x0000000000000000000000000000000000000000",
        }

        # Initialize signer
        self._account: Any = None
        if self._private_key:
            self._init_account()

    def _init_account(self) -> None:
        """Initialize eth_account signer."""
        try:
            from eth_account import Account
            self._account = Account.from_key(self._private_key)
            self._wallet_address = self._account.address
            logger.info(
                "eip712_signer_init",
                address=self._wallet_address[:10] + "...",
                network=self._network,
            )
        except ImportError:
            logger.warning("eth_account_not_installed", hint="pip install eth-account")
        except Exception as e:
            logger.error("eip712_signer_init_error", error=str(e))

    @property
    def address(self) -> str:
        return self._wallet_address

    @property
    def is_configured(self) -> bool:
        return self._account is not None

    def _next_nonce(self) -> int:
        self._nonce_counter += 1
        return self._nonce_counter

    def _sign_typed_data(
        self,
        primary_type: str,
        message: dict[str, Any],
    ) -> str:
        """Sign EIP-712 typed data and return hex signature."""
        if not self._account:
            raise RuntimeError("EIP-712 signer not configured — set HYPERLIQUID_SECRET")

        try:
            from eth_account import Account
            from eth_account.messages import encode_typed_data

            types = {**DOMAIN_TYPES, primary_type: ACTION_TYPES[primary_type]}

            signable = encode_typed_data(
                domain_data=self._domain,
                message_types=types,
                primary_type=primary_type,
                message_data=message,
            )
            signed = Account.sign_message(signable, private_key=self._private_key)
            return signed.signature.hex()
        except ImportError:
            # Fallback: use raw signing
            return self._sign_fallback(primary_type, message)

    def _sign_fallback(
        self,
        primary_type: str,
        message: dict[str, Any],
    ) -> str:
        """Fallback: eth_account is required for EIP-712 signing."""
        raise RuntimeError(
            "EIP-712 signing requires eth_account with encode_typed_data support. "
            "Install: pip install eth-account>=0.10"
        )

    # ── Order Signing ─────────────────────────────────────────────────────────

    def sign_order(
        self,
        asset_index: int,
        is_buy: bool,
        size: float,
        price: float,
        reduce_only: bool = False,
    ) -> SignedAction:
        """Sign an order for Hyperliquid submission."""
        nonce = self._next_nonce()

        # Hyperliquid uses integer representation (multiply by 10^8)
        message = {
            "asset": asset_index,
            "isBuy": is_buy,
            "limitPx": int(price * 10**8),
            "sz": int(size * 10**8),
            "reduceOnly": reduce_only,
            "nonce": nonce,
        }

        signature = self._sign_typed_data("Order", message)

        action = {
            "type": "order",
            "orders": [{
                "a": asset_index,
                "b": is_buy,
                "p": str(price),
                "s": str(size),
                "r": reduce_only,
                "t": {"limit": {"tif": "Gtc"}},
            }],
            "grouping": "na",
        }

        logger.debug(
            "order_signed",
            asset=asset_index,
            side="buy" if is_buy else "sell",
            size=size,
            price=price,
        )

        return SignedAction(
            action=action,
            signature=signature,
            nonce=nonce,
            wallet_address=self._wallet_address,
        )

    def sign_cancel(self, asset_index: int, order_id: int) -> SignedAction:
        """Sign an order cancellation."""
        message = {
            "asset": asset_index,
            "oid": order_id,
        }

        signature = self._sign_typed_data("Cancel", message)

        action = {
            "type": "cancel",
            "cancels": [{"a": asset_index, "o": order_id}],
        }

        return SignedAction(
            action=action,
            signature=signature,
            nonce=0,
            wallet_address=self._wallet_address,
        )

    def sign_transfer(
        self,
        destination: str,
        amount: float,
    ) -> SignedAction:
        """Sign a USDC transfer."""
        nonce = self._next_nonce()
        message = {
            "destination": destination,
            "amount": int(amount * 10**6),  # USDC 6 decimals
            "nonce": nonce,
        }

        signature = self._sign_typed_data("Transfer", message)

        action = {
            "type": "usdTransfer",
            "destination": destination,
            "amount": str(amount),
        }

        return SignedAction(
            action=action,
            signature=signature,
            nonce=nonce,
            wallet_address=self._wallet_address,
        )

    def sign_vault_deposit(
        self,
        vault_address: str,
        amount: float,
    ) -> SignedAction:
        """Sign a vault deposit."""
        nonce = self._next_nonce()
        message = {
            "vault": vault_address,
            "amount": int(amount * 10**6),
            "isDeposit": True,
            "nonce": nonce,
        }

        signature = self._sign_typed_data("VaultTransfer", message)

        action = {
            "type": "vaultTransfer",
            "vault": vault_address,
            "isDeposit": True,
            "usd": str(amount),
        }

        return SignedAction(
            action=action,
            signature=signature,
            nonce=nonce,
            wallet_address=self._wallet_address,
        )

    def sign_vault_withdraw(
        self,
        vault_address: str,
        amount: float,
    ) -> SignedAction:
        """Sign a vault withdrawal."""
        nonce = self._next_nonce()
        message = {
            "vault": vault_address,
            "amount": int(amount * 10**6),
            "isDeposit": False,
            "nonce": nonce,
        }

        signature = self._sign_typed_data("VaultTransfer", message)

        action = {
            "type": "vaultTransfer",
            "vault": vault_address,
            "isDeposit": False,
            "usd": str(amount),
        }

        return SignedAction(
            action=action,
            signature=signature,
            nonce=nonce,
            wallet_address=self._wallet_address,
        )

    # ── Utilities ─────────────────────────────────────────────────────────────

    def get_asset_index(self, symbol: str) -> int | None:
        """Get asset index for a symbol. Must query exchange meta first."""
        # Common Hyperliquid indices (mainnet)
        KNOWN_ASSETS = {
            "BTC": 0, "ETH": 1, "ATOM": 2, "MATIC": 3, "DYDX": 4,
            "SOL": 5, "AVAX": 6, "BNB": 7, "APE": 8, "OP": 9,
            "LTC": 10, "ARB": 11, "DOGE": 12, "INJ": 13, "SUI": 14,
            "kPEPE": 15, "LINK": 16, "CRV": 17, "SEI": 18, "RUNE": 19,
            "TIA": 20, "FTM": 21, "APT": 22, "BLUR": 23, "NEAR": 24,
        }
        return KNOWN_ASSETS.get(symbol.upper())

    def sign_pair_entry(
        self,
        symbol_a: str,
        symbol_b: str,
        size_a: float,
        size_b: float,
        price_a: float,
        price_b: float,
        direction: str = "long_spread",
    ) -> list[SignedAction]:
        """
        Sign both legs of a stat-arb pair entry.

        direction:
        - "long_spread": buy A, sell B
        - "short_spread": sell A, buy B
        """
        idx_a = self.get_asset_index(symbol_a)
        idx_b = self.get_asset_index(symbol_b)

        if idx_a is None or idx_b is None:
            raise ValueError(f"Unknown asset: {symbol_a if idx_a is None else symbol_b}")

        if direction == "long_spread":
            is_buy_a, is_buy_b = True, False
        else:
            is_buy_a, is_buy_b = False, True

        leg_a = self.sign_order(idx_a, is_buy_a, size_a, price_a)
        leg_b = self.sign_order(idx_b, is_buy_b, size_b, price_b)

        return [leg_a, leg_b]
