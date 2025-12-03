// SPDX-License-Identifier: MIT
pragma solidity 0.8.20; // Ensure this is the exact version 0.8.20

/**
 * @title PredictionLogger
 * @dev A smart contract to log brain tumor detection predictions immutably.
 */
contract PredictionLogger {
    // A structure to hold the details of each prediction
    struct Prediction {
        string userId;
        string fileHash;
        string predictionLabel;
        uint256 timestamp;
        bytes32 transactionHash;
    }

    // An array to store all prediction records
    Prediction[] public predictions;

    // An event that is emitted each time a prediction is logged
    event PredictionLogged(
        uint256 indexed recordId,
        string userId,
        string fileHash,
        string predictionLabel,
        uint256 timestamp,
        bytes32 transactionHash
    );

    function logPrediction(
        string memory _userId,
        string memory _fileHash,
        string memory _predictionLabel,
        bytes32 _transactionHash
    ) public {
        uint256 recordId = predictions.length;

        predictions.push(Prediction({
            userId: _userId,
            fileHash: _fileHash,
            predictionLabel: _predictionLabel,
            timestamp: block.timestamp,
            transactionHash: _transactionHash
        }));

        emit PredictionLogged(
            recordId,
            _userId,
            _fileHash,
            _predictionLabel,
            block.timestamp,
            _transactionHash
        );
    }

    function getPredictionCount() public view returns (uint256) {
        return predictions.length;
    }
}