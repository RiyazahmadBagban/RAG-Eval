from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class Student(BaseModel):
    name: str = 'nitish'
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(gt=0, lt=10, default=5, description='the cgpa of the student')

new_student = {'age': '32', 'email': 'abc@gmail.com'}

student = Student(**new_student)

# print(student)

# stud_dict = dict(student)
# print(stud_dict['age'])
stu = student.model_dump_json()
parsed_student = Student.model_validate_json(stu)
print(parsed_student.name)