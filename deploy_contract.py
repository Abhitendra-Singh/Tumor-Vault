import json
import solcx
from web3 import Web3
from eth_account import Account
import os

# --- Configuration ---
GANACHE_URL = "http://127.0.0.1:8545"  # Default Ganache RPC server URL
PRIVATE_KEY = "0x00c7dd430ceea0a0912bf2a090b4edb88f9494f18f72df3a6005579d7f492c5a"
SOLC_VERSION = "0.8.20" # Explicitly setting the compiler version

SOLIDITY_SOURCE_PATH = os.path.join("contracts", "PredictionLogger.sol")
CONTRACT_NAME = "PredictionLogger"
OUTPUT_FILE = "contract_info.json"


def compile_and_deploy():
    """Compile and deploy the Solidity contract to Ganache."""

    if PRIVATE_KEY == "YOUR_GANACHE_PRIVATE_KEY_HERE":
        print("❌ ERROR: Replace placeholder private key with your actual Ganache key.")
        return

    print("🔗 Connecting to Ganache...")
    w3 = Web3(Web3.HTTPProvider(GANACHE_URL))
    if not w3.is_connected():
        print("❌ Failed to connect to Ganache. Ensure it's running on port 8545.")
        return

    # --- Load deployer account ---
    try:
        deployer_account = Account.from_key(PRIVATE_KEY)
        deployer_address = deployer_account.address
        print(f"✅ Using account address: {deployer_address}")
    except Exception as e:
        print(f"❌ Invalid private key: {e}")
        return

    # --- Compile Solidity Contract ---
    print(f"🛠 Compiling {SOLIDITY_SOURCE_PATH}...")
    try:
        print(f"📦 Ensuring solc version {SOLC_VERSION} is installed...")
        solcx.install_solc(SOLC_VERSION)

        with open(SOLIDITY_SOURCE_PATH, "r") as file:
            source_code = file.read()

        # Added evm_version='istanbul' to force EVM compatibility
        compiled_sol = solcx.compile_files(
            [SOLIDITY_SOURCE_PATH],
            output_values=["abi", "bin"],
            solc_version=SOLC_VERSION,
            optimize=False,
            evm_version='istanbul' # FIX: Explicitly set EVM version for compatibility
        )

        contract_id, contract_interface = compiled_sol.popitem()
        abi = contract_interface["abi"]
        bytecode = contract_interface["bin"]
        print("✅ Contract compiled successfully.")
    except Exception as e:
        print(f"❌ Compilation failed: {e}")
        return

    # --- Deploy Contract ---
    print("🚀 Deploying contract to Ganache...")
    try:
        Contract = w3.eth.contract(abi=abi, bytecode=bytecode)

        # Build constructor transaction (no args needed for this contract)
        # Gas limit increased to prevent masked Out-of-Gas errors
        txn = Contract.constructor().build_transaction({
            "from": deployer_address,
            "nonce": w3.eth.get_transaction_count(deployer_address),
            "gas": 3_500_000, # FIX: Increased gas limit
            "gasPrice": w3.eth.gas_price,
        })

        signed_txn = w3.eth.account.sign_transaction(txn, private_key=PRIVATE_KEY)
        tx_hash = w3.eth.send_raw_transaction(signed_txn.raw_transaction)

        print("⏳ Waiting for transaction to be mined...")
        tx_receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

        # Check for deployment status in the receipt
        if tx_receipt.status == 0:
            raise Exception("Transaction failed. Check Ganache logs for details.")

        contract_address = tx_receipt.contractAddress
        print(f"✅ Contract deployed successfully at address: {contract_address}")
    except Exception as e:
        print("❌ Deployment failed:")
        # We specifically print the raw response that contains the VM Exception
        print(f"The raw response is: {getattr(e, 'args', ('No detailed error found.',))[0]}")
        print("💡 HINT: Try running 'python -m solcx.main clean' and then re-deploying.")
        return

    # --- Save contract info ---
    try:
        contract_info = {"abi": abi, "address": contract_address}
        with open(OUTPUT_FILE, "w") as f:
            json.dump(contract_info, f, indent=4)
        print(f"📁 Contract ABI and address saved to {OUTPUT_FILE}")
    except Exception as e:
        print(f"⚠️ Could not save contract info: {e}")


if __name__ == "__main__":
    compile_and_deploy()