from pydantic import BaseModel, Field, computed_field
from typing import Annotated, Literal

class UserInput(BaseModel):

    gender: Annotated[Literal["Female", "Male"], Field(..., description="The customer's gender.")]
    age: Annotated[int, Field(..., ge=18, lt=120, description="Age of the user")]
    Partner: Annotated[Literal["Yes", "No"], Field(..., description="Indicates whether the customer has a partner.")]
    Dependents: Annotated[Literal["Yes", "No"], Field(..., description="Indicates whether the customer has dependents.")]
    tenure: Annotated[int, Field(..., ge=0, description="Number of months the customer has been with the company.")]
    PhoneService: Annotated[Literal["No", "Yes"], Field(..., description="Indicates whether the customer subscribes to phone service.")]
    MultipleLines: Annotated[Literal["No", "Yes", "No phone service"], Field(..., description="Indicates whether the customer has multiple phone lines.")]
    InternetService: Annotated[Literal["No", "DSL", "Fiber optic"], Field(..., description="Type of internet service subscribed to by the customer.")]
    OnlineSecurity: Annotated[Literal["No", "Yes", "No internet service"], Field(..., description="Indicates whether the customer subscribes to online security service.")]
    OnlineBackup: Annotated[Literal["No", "Yes", "No internet service"], Field(..., description="Indicates whether the customer subscribes to online backup service.")]
    DeviceProtection: Annotated[Literal["No", "Yes", "No internet service"], Field(..., description="Indicates whether the customer subscribes to device protection service.")]
    TechSupport: Annotated[Literal["No", "Yes", "No internet service"], Field(..., description="Indicates whether the customer subscribes to technical support service.")]
    StreamingTV: Annotated[Literal["No", "Yes", "No internet service"], Field(..., description="Indicates whether the customer subscribes to streaming TV service.")]
    StreamingMovies: Annotated[Literal["No", "Yes", "No internet service"], Field(..., description="Indicates whether the customer subscribes to streaming movies service.")]
    Contract: Annotated[Literal["Month-to-month", "One year", "Two year"], Field(..., description="	Type of contract held by the customer.")]
    PaperlessBilling: Annotated[Literal["Yes", "No"], Field(..., description="Indicates whether the customer uses paperless billing.")]
    PaymentMethod: Annotated[Literal["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"], Field(..., description="Payment method used by the customer.")]
    MonthlyCharges: Annotated[float, Field(..., gt=0, description="The total amount charged to the customer monthly.")]
    TotalCharges: Annotated[float, Field(..., ge=0, description="The total amount of charged to the customer in all time.")]


    @computed_field
    @property
    def SeniorCitizen(self) -> int:
        return int(self.age >= 65)
