import os
import json
import hashlib
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from web3 import Web3
from eth_account import Account
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import warnings

# --- Configuration ---
GANACHE_URL = "http://127.0.0.1:8545"
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MODEL_PATH = "brain_tumor_model.h5"
CONTRACT_INFO_PATH = "contract_info.json"

# Image + classes config (must match training)
IMG_SIZE = (224, 224)
CLASS_LABELS = ["glioma", "meningioma", "notumor", "pituitary"]

# ⚠️ This private key MUST match deploy_contract.py / Ganache account
PRIVATE_KEY = "0x00c7dd430ceea0a0912bf2a090b4edb88f9494f18f72df3a6005579d7f492c5a"

# --- Flask App Initialization ---
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Ensure the upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Suppress TensorFlow Warnings ---
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# --- Load Model and Contract Info ---
model = None
contract_address = None
abi = None

try:
    print("🧠 Loading Keras model...")
    model = load_model(MODEL_PATH)
    print("✅ Model loaded successfully.")

    print("📄 Loading contract information...")
    with open(CONTRACT_INFO_PATH) as f:
        contract_info = json.load(f)
    contract_address = contract_info["address"]
    abi = contract_info["abi"]
    print("✅ Contract ABI and address loaded.")

except FileNotFoundError as e:
    print(f"❌ Error: Could not find a required file: {e.filename}.")
    print("💡 Please make sure 'brain_tumor_model.h5' and 'contract_info.json' exist.")
except Exception as e:
    print(f"❌ An unexpected error occurred during initialization: {e}")

# --- Helper Functions ---
def allowed_file(filename: str) -> bool:
    """Checks if a filename has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_file_hash(filepath: str) -> str:
    """Computes the SHA-256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


# --- Flask Routes ---
@app.route("/", methods=["GET"])
def index():
    """Renders the main upload page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Handles image upload, prediction, and blockchain logging."""
    if model is None or contract_address is None:
        return (
            jsonify(
                {
                    "error": "Server is not properly configured. "
                    "Check server logs for missing files."
                }
            ),
            500,
        )

    if "file" not in request.files:
        return jsonify({"error": "No file part in the request."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if file and allowed_file(file.filename):
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        # --- Image Preprocessing and Prediction ---
        try:
            img = image.load_img(filepath, target_size=IMG_SIZE)  # (224, 224)
            img_array = image.img_to_array(img)
            img_array = img_array / 255.0  # normalize like training
            img_array = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)

            predictions = model.predict(img_array, verbose=0)
            predicted_class_index = int(np.argmax(predictions[0]))
            predicted_class = CLASS_LABELS[predicted_class_index]
            confidence = float(np.max(predictions[0])) * 100.0

        except Exception as e:
            app.logger.exception("Prediction failed")
            return (
                jsonify(
                    {
                        "error": "Prediction failed.",
                        "details": str(e),
                    }
                ),
                500,
            )

        # --- Log prediction to blockchain ---
        blockchain_tx_hash = "NOT LOGGED: Check connection"
        file_hash = get_file_hash(filepath)
        user_id = "user-001"  # Example user ID

        try:
            print("✍️ Logging prediction to the blockchain...")
            w3 = Web3(Web3.HTTPProvider(GANACHE_URL))
            if not w3.is_connected():
                raise ConnectionError("Could not connect to Ganache.")

            # Get deployer account from private key
            deployer_account = Account.from_key(PRIVATE_KEY)
            deployer_address = deployer_account.address

            contract = w3.eth.contract(address=contract_address, abi=abi)

            # Convert file_hash to bytes32 for the contract
            hash_bytes32 = w3.to_bytes(hexstr=file_hash)

            # Build the transaction
            nonce = w3.eth.get_transaction_count(deployer_address)
            txn = contract.functions.logPrediction(
                user_id,
                file_hash,
                predicted_class,
                hash_bytes32,
            ).build_transaction(
                {
                    "chainId": w3.eth.chain_id,
                    "gas": 2000000,
                    "gasPrice": w3.eth.gas_price,
                    "from": deployer_address,
                    "nonce": nonce,
                }
            )

            signed_txn = w3.eth.account.sign_transaction(
                txn, private_key=PRIVATE_KEY
            )
            tx_hash = w3.eth.send_raw_transaction(signed_txn.raw_transaction)

            print("⏳ Waiting for transaction receipt...")
            tx_receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

            blockchain_tx_hash = tx_receipt.transactionHash.hex()
            print(f"✅ Successfully logged. Tx Hash: {blockchain_tx_hash}")

        except Exception as e:
            print("❌ Blockchain logging failed!")
            print(f"   ERROR TYPE: {type(e).__name__}")
            print(f"   ERROR DETAILS: {e}")
            blockchain_tx_hash = f"Failed: {type(e).__name__}"

        # --- Return success as JSON ---
        return (
            jsonify(
                {
                    "prediction": predicted_class.capitalize(),
                    "confidence": f"{confidence:.2f}%",
                    "image_file": filename,
                    "blockchain_receipt": {
                        "userId": user_id,
                        "imageHash": file_hash,
                        "transactionHash": blockchain_tx_hash,
                    },
                }
            ),
            200,
        )

    # If file type is not allowed
    return jsonify({"error": "File type not allowed. Use PNG, JPG, or JPEG."}), 400


if __name__ == "__main__":
    app.run(debug=True)
