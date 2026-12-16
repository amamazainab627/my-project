from firebase_service import initialize_firebase, get_firestore


def find_reservation(vehicle_plate):

    initialize_firebase()

    firestore_db = get_firestore()

    reservations_ref = firestore_db.collection("reservations")

    print()
    print("Searching reservation for:")
    print(vehicle_plate)
    print("--------------------------------")

    # Search using vehiclePlate
    results = reservations_ref.where(
        "vehiclePlate",
        "==",
        vehicle_plate
    ).stream()

    reservations = []

    for document in results:

        data = document.to_dict()

        reservations.append({
            "documentId": document.id,
            "data": data
        })

    return reservations


def main():

    print("========================================")
    print(" Reservation Search Test")
    print("========================================")

    plate = input(
        "Enter vehicle plate to search: "
    ).strip().upper()

    reservations = find_reservation(plate)

    print()

    if not reservations:

        print("NO RESERVATION FOUND")

        return

    print("Reservation(s) found:")
    print("--------------------------------")

    for reservation in reservations:

        print(
            "Firestore Document ID:",
            reservation["documentId"]
        )

        data = reservation["data"]

        print(
            "Reservation ID:",
            data.get("reservationId")
        )

        print(
            "Vehicle Plate:",
            data.get("vehiclePlate")
        )

        print(
            "Plate Number:",
            data.get("plateNumber")
        )

        print(
            "Slot:",
            data.get("slotName")
        )

        print(
            "Status:",
            data.get("status")
        )

        print(
            "Payment Status:",
            data.get("paymentStatus")
        )

        print("--------------------------------")


if __name__ == "__main__":
    main()