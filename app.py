

complaints = []

def add_complaint():
    student = input("Enter student name: ")
    description = input("Enter complaint: ")
    location = input("Enter place of issue: ")
    


    complaint = {
    "id": len(complaints) + 1,
    "student": student,
    "description": description,
    "location": location,
    "status": "Pending"

}


    complaints.append(complaint)

    print("Complaint added successfully!")
    print("Complaint ID:", complaint["id"])

add_complaint()

















