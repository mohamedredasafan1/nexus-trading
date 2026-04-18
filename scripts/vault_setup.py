"""Vault setup script — initialize and configure a Hyperliquid vault for NEXUS.

Steps:
1. Validate wallet configuration
2. Query current vault status (or create new vault)
3. Set vault parameters (management fee, performance fee)
4. Deposit initial capital
5. Verify vault is operational

Usage:
    python scripts/vault_setup.py --network testnet --deposit 1000
    python scripts/vault_setup.py --status
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def check_vault_status() -> dict:
    """Query current vault status."""
    from nexus.core.adapters.hyperliquid_client import HyperliquidClient
    from nexus.config import get_settings

    cfg = get_settings()
    client = HyperliquidClient()

    vault_addr = cfg.hyperliquid_vault_address
    if not vault_addr:
        print("[!] No vault address configured (HYPERLIQUID_VAULT_ADDRESS)")
        return {}

    print(f"[*] Querying vault: {vault_addr[:10]}...{vault_addr[-6:]}")

    try:
        state = await client.get_user_state(vault_addr)
        margin = state.get("marginSummary", {})

        status = {
            "vault_address": vault_addr,
            "account_value": float(margin.get("accountValue", 0)),
            "total_margin_used": float(margin.get("totalMarginUsed", 0)),
            "total_ntl_pos": float(margin.get("totalNtlPos", 0)),
            "positions": len(state.get("assetPositions", [])),
        }

        print(f"  Account value: ${status['account_value']:,.2f}")
        print(f"  Margin used:   ${status['total_margin_used']:,.2f}")
        print(f"  Positions:     {status['positions']}")
        return status

    except Exception as e:
        print(f"[!] Error querying vault: {e}")
        return {}
    finally:
        await client.close()


async def deposit_to_vault(amount: float) -> bool:
    """Deposit USDC into the vault."""
    from nexus.core.adapters.eip712_signer import EIP712Signer
    from nexus.core.adapters.hyperliquid_client import HyperliquidClient
    from nexus.config import get_settings

    cfg = get_settings()
    signer = EIP712Signer()
    client = HyperliquidClient()

    vault_addr = cfg.hyperliquid_vault_address
    if not vault_addr:
        print("[!] No vault address configured")
        return False

    if not signer.is_configured:
        print("[!] EIP-712 signer not configured — set HYPERLIQUID_SECRET")
        return False

    print(f"[*] Depositing ${amount:,.2f} to vault {vault_addr[:10]}...")

    try:
        signed = signer.sign_vault_deposit(vault_addr, amount)
        result = await client._request("POST", "/exchange", {
            "action": signed.action,
            "nonce": signed.nonce,
            "signature": {"r": signed.signature[:66], "s": "0x" + signed.signature[66:130], "v": int(signed.signature[130:], 16)},
        }, signed=True)

        if isinstance(result, dict) and result.get("status") == "ok":
            print(f"[+] Deposit successful: ${amount:,.2f}")
            return True
        else:
            print(f"[!] Deposit response: {result}")
            return False
    except Exception as e:
        print(f"[!] Deposit error: {e}")
        return False
    finally:
        await client.close()


async def validate_setup() -> bool:
    """Validate all vault prerequisites."""
    from nexus.config import get_settings

    cfg = get_settings()
    checks: list[tuple[str, bool, str]] = []

    # Check wallet
    has_key = bool(cfg.hyperliquid_key)
    checks.append(("Wallet address", has_key, cfg.hyperliquid_key[:10] + "..." if has_key else "NOT SET"))

    # Check secret
    has_secret = bool(cfg.hyperliquid_secret)
    checks.append(("Private key", has_secret, "configured" if has_secret else "NOT SET"))

    # Check vault address
    has_vault = bool(cfg.hyperliquid_vault_address)
    checks.append(("Vault address", has_vault, cfg.hyperliquid_vault_address[:10] + "..." if has_vault else "NOT SET"))

    # Check network
    checks.append(("Network", True, cfg.hyperliquid_network))

    # Check EIP-712 signer
    try:
        from nexus.core.adapters.eip712_signer import EIP712Signer
        signer = EIP712Signer()
        checks.append(("EIP-712 signer", signer.is_configured, signer.address[:10] + "..." if signer.address else "NOT CONFIGURED"))
    except Exception as e:
        checks.append(("EIP-712 signer", False, str(e)[:50]))

    # Print results
    print("\n=== NEXUS Vault Setup Validation ===\n")
    all_pass = True
    for name, ok, detail in checks:
        status = "[OK]" if ok else "[FAIL]"
        print(f"  {status:6s} {name}: {detail}")
        if not ok:
            all_pass = False

    print(f"\n{'All checks passed!' if all_pass else 'Some checks failed — fix before proceeding.'}\n")
    return all_pass


async def main() -> None:
    parser = argparse.ArgumentParser(description="NEXUS Vault Setup")
    parser.add_argument("--status", action="store_true", help="Check vault status")
    parser.add_argument("--validate", action="store_true", help="Validate configuration")
    parser.add_argument("--deposit", type=float, help="Deposit amount (USD)")
    parser.add_argument("--network", default="testnet", choices=["mainnet", "testnet"])
    args = parser.parse_args()

    if args.validate or (not args.status and not args.deposit):
        await validate_setup()

    if args.status:
        await check_vault_status()

    if args.deposit:
        if args.deposit <= 0:
            print("[!] Deposit amount must be positive")
            return
        if args.network == "mainnet":
            confirm = input(f"Confirm MAINNET deposit of ${args.deposit:,.2f}? (yes/no): ")
            if confirm.lower() != "yes":
                print("Aborted.")
                return
        await deposit_to_vault(args.deposit)


if __name__ == "__main__":
    asyncio.run(main())
