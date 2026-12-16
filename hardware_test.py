from datetime import datetime, timezone

from firebase_service import initialize_firebase
from firebase_admin import db


print("================================")
print(" Hardware ANPR Firebase Test")
print("================================")

try:

    initialize_firebase()

    anpr_ref = db.reference("hardware/Anpr")

    test_data = {
        "result": "TEST",
        "confidence": 0.95,
        "detectedPlate": "ABC123",
        "reservationId": "TEST_RESERVATION",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

    anpr_ref.update(test_data)

    print()
    print("ANPR data written successfully!")
    print()
    print(test_data)

except Exception as e:

    print()
    print("ERROR:")
    print(e)