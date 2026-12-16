from firebase_service import get_firestore


def main():
    print("\nConnecting to Firestore...")

    firestore_db = get_firestore()

    print("\nReading reservations collection...")

    documents = list(
        firestore_db
        .collection("reservations")
        .limit(10)
        .stream()
    )

    print(
        f"\nReservations found: {len(documents)}"
    )

    for document in documents:
        data = document.to_dict()

        print("----------------------------------")
        print(f"Document ID: {document.id}")
        print(
            "Plate:",
            data.get(
                "vehiclePlate",
                data.get("plateNumber"),
            ),
        )
        print("Status:", data.get("status"))
        print(
            "Payment:",
            data.get("paymentStatus"),
        )


if __name__ == "__main__":
    main()