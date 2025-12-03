npm install -g solc
pip install -r requirements.txt
npm install -g ganache-cli
ganache-cli (split terminal here)
python deploy_contract.py
python model_training.py
************When restart, restart ganache-cli , then replace one private key to both deploy_contract.py and app.py. then restart from line 4**********************
flask run