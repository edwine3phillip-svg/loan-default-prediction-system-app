import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Default Risk Prediction System", layout="centered")

st.title("Loan Default Risk Prediction System - Prototype")
st.caption(
    "This educational prototype estimates loan default probabilities and assigns risk categories to flag cases for closer review, supporting human-led credit decisions rather than automated loan approvals or rejections."
)

@st.cache_resource
def load_pipeline():
    return joblib.load("alpha_dreamers_lr_pipeline.joblib")

try:
    model = load_pipeline()
except Exception as exc:
    st.error(f"Could not load model pipeline: {exc}")
    st.stop()

cat_options = {
    "Married/Single": ["single", "married"],
    "House_Ownership": ["rented", "owned", "norent_noown"],
    "Car_Ownership": ["no", "yes"],
    "Profession": ['Air_traffic_controller', 'Analyst', 'Architect', 'Army_officer', 'Artist', 'Aviator', 'Biomedical_Engineer', 'Chartered_Accountant', 'Chef', 'Chemical_engineer', 'Civil_engineer', 'Civil_servant', 'Comedian', 'Computer_hardware_engineer', 'Computer_operator', 'Consultant', 'Dentist', 'Design_Engineer', 'Designer', 'Drafter', 'Economist', 'Engineer', 'Fashion_Designer', 'Financial_Analyst', 'Firefighter', 'Flight_attendant', 'Geologist', 'Graphic_Designer', 'Hotel_Manager', 'Industrial_Engineer', 'Lawyer', 'Librarian', 'Magistrate', 'Mechanical_engineer', 'Microbiologist', 'Official', 'Petroleum_Engineer', 'Physician', 'Police_officer', 'Politician', 'Psychologist', 'Scientist', 'Secretary', 'Software_Developer', 'Statistician', 'Surgeon', 'Surveyor', 'Technical_writer', 'Technician', 'Technology_specialist', 'Web_designer'],
    "CITY": ['Adoni', 'Agartala', 'Agra', 'Ahmedabad', 'Ahmednagar', 'Aizawl', 'Ajmer', 'Akola', 'Alappuzha', 'Aligarh', 'Allahabad', 'Alwar', 'Amaravati', 'Ambala', 'Ambarnath', 'Ambattur', 'Amravati', 'Amritsar', 'Amroha', 'Anand', 'Anantapur', 'Anantapuram', 'Arrah', 'Asansol', 'Aurangabad', 'Avadi', 'Bahraich', 'Ballia', 'Bally', 'Bangalore', 'Baranagar', 'Barasat', 'Bardhaman', 'Bareilly', 'Bathinda', 'Begusarai', 'Belgaum', 'Bellary', 'Berhampore', 'Berhampur', 'Bettiah', 'Bhagalpur', 'Bhalswa_Jahangir_Pur', 'Bharatpur', 'Bhatpara', 'Bhavnagar', 'Bhilai', 'Bhilwara', 'Bhimavaram', 'Bhind', 'Bhiwandi', 'Bhiwani', 'Bhopal', 'Bhubaneswar', 'Bhusawal', 'Bidar', 'Bidhannagar', 'Bihar_Sharif', 'Bijapur', 'Bikaner', 'Bilaspur', 'Bokaro', 'Bongaigaon', 'Bulandshahr', 'Burhanpur', 'Buxar', 'Chandigarh_city', 'Chandrapur', 'Chapra', 'Chennai', 'Chinsurah', 'Chittoor', 'Coimbatore', 'Cuttack', 'Danapur', 'Darbhanga', 'Davanagere', 'Dehradun', 'Dehri', 'Delhi_city', 'Deoghar', 'Dewas', 'Dhanbad', 'Dharmavaram', 'Dhule', 'Dibrugarh', 'Dindigul', 'Durg', 'Durgapur', 'Eluru', 'Erode', 'Etawah', 'Faridabad', 'Farrukhabad', 'Fatehpur', 'Firozabad', 'Gandhidham', 'Gandhinagar', 'Gangtok', 'Gaya', 'Ghaziabad', 'Giridih', 'Gopalpur', 'Gorakhpur', 'Gudivada', 'Gulbarga', 'Guna', 'Guntakal', 'Guntur', 'Gurgaon', 'Guwahati', 'Gwalior', 'Hajipur', 'Haldia', 'Hapur', 'Haridwar', 'Hazaribagh', 'Hindupur', 'Hospet', 'Hosur', 'Howrah', 'Hubliâ€“Dharwad', 'Hyderabad', 'Ichalkaranji', 'Imphal', 'Indore', 'Jabalpur', 'Jaipur', 'Jalandhar', 'Jalgaon', 'Jalna', 'Jamalpur', 'Jammu', 'Jamnagar', 'Jamshedpur', 'Jaunpur', 'Jehanabad', 'Jhansi', 'Jodhpur', 'Jorhat', 'Junagadh', 'Kadapa', 'Kakinada', 'Kalyan-Dombivli', 'Kamarhati', 'Kanpur', 'Karaikudi', 'Karawal_Nagar', 'Karimnagar', 'Karnal', 'Katihar', 'Katni', 'Kavali', 'Khammam', 'Khandwa', 'Kharagpur', 'Khora,_Ghaziabad', 'Kirari_Suleman_Nagar', 'Kishanganj', 'Kochi', 'Kolhapur', 'Kolkata', 'Kollam', 'Korba', 'Kota', 'Kottayam', 'Kozhikode', 'Kulti', 'Kumbakonam', 'Kurnool', 'Latur', 'Loni', 'Lucknow', 'Ludhiana', 'Machilipatnam', 'Madanapalle', 'Madhyamgram', 'Madurai', 'Mahbubnagar', 'Maheshtala', 'Malda', 'Malegaon', 'Mangalore', 'Mango', 'Mathura', 'Mau', 'Medininagar', 'Meerut', 'Mehsana', 'Mira-Bhayandar', 'Miryalaguda', 'Mirzapur', 'Moradabad', 'Morbi', 'Morena', 'Motihari', 'Mumbai', 'Munger', 'Muzaffarnagar', 'Muzaffarpur', 'Mysore', 'Nadiad', 'Nagaon', 'Nagercoil', 'Nagpur', 'Naihati', 'Nanded', 'Nandyal', 'Nangloi_Jat', 'Narasaraopet', 'Nashik', 'Navi_Mumbai', 'Nellore', 'New_Delhi', 'Nizamabad', 'Noida', 'North_Dumdum', 'Ongole', 'Orai', 'Ozhukarai', 'Pali', 'Pallavaram', 'Panchkula', 'Panihati', 'Panipat', 'Panvel', 'Parbhani', 'Patiala', 'Patna', 'Phagwara', 'Phusro', 'Pimpri-Chinchwad', 'Pondicherry', 'Proddatur', 'Pudukkottai', 'Pune', 'Purnia', 'Raebareli', 'Raichur', 'Raiganj', 'Raipur', 'Rajahmundry', 'Rajkot', 'Rajpur_Sonarpur', 'Ramagundam', 'Ramgarh', 'Rampur', 'Ranchi', 'Ratlam', 'Raurkela_Industrial_Township', 'Rewa', 'Rohtak', 'Rourkela', 'Sagar', 'Saharanpur', 'Saharsa', 'Salem', 'Sambalpur', 'Sambhal', 'Sangli-Miraj_&_Kupwad', 'Sasaram', 'Satara', 'Satna', 'Secunderabad', 'Serampore', 'Shahjahanpur', 'Shimla', 'Shimoga', 'Shivpuri', 'Sikar', 'Silchar', 'Siliguri', 'Singrauli', 'Sirsa', 'Siwan', 'Solapur', 'Sonipat', 'South_Dumdum', 'Sri_Ganganagar', 'Srikakulam', 'Srinagar', 'Sultan_Pur_Majra', 'Surat', 'Surendranagar_Dudhrej', 'Suryapet', 'Tadepalligudem', 'Tadipatri', 'Tenali', 'Tezpur', 'Thane', 'Thanjavur', 'Thiruvananthapuram', 'Thoothukudi', 'Thrissur', 'Tinsukia', 'Tiruchirappalli', 'Tirunelveli', 'Tirupati', 'Tiruppur', 'Tiruvottiyur', 'Tumkur', 'Udaipur', 'Udupi', 'Ujjain', 'Ulhasnagar', 'Uluberia', 'Unnao', 'Vadodara', 'Varanasi', 'Vasai-Virar', 'Vellore', 'Vijayanagaram', 'Vijayawada', 'Visakhapatnam', 'Warangal', 'Yamunanagar'],
    "STATE": ['Andhra_Pradesh', 'Assam', 'Bihar', 'Chandigarh', 'Chhattisgarh', 'Delhi', 'Gujarat', 'Haryana', 'Himachal_Pradesh', 'Jammu_and_Kashmir', 'Jharkhand', 'Karnataka', 'Kerala', 'Madhya_Pradesh', 'Maharashtra', 'Manipur', 'Mizoram', 'Odisha', 'Puducherry', 'Punjab', 'Rajasthan', 'Sikkim', 'Tamil_Nadu', 'Telangana', 'Tripura', 'Uttar_Pradesh', 'Uttarakhand', 'West_Bengal'],
}

with st.form("applicant_form"):
    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input("Annual Income", min_value=0, max_value=50_000_000, value=600_000, step=10_000)
        age = st.number_input("Age", min_value=18, max_value=100, value=32)
        experience = st.number_input("Total Work Experience (years)", min_value=0, max_value=60, value=8)
        job_yrs = st.number_input("Current Job Tenure (years)", min_value=0, max_value=50, value=4)
        house_yrs = st.number_input("Current House Tenure (years)", min_value=0, max_value=50, value=5)

    with col2:
        marital = st.selectbox("Marital Status", cat_options["Married/Single"])
        house = st.selectbox("House Ownership", cat_options["House_Ownership"])
        car = st.selectbox("Car Ownership", cat_options["Car_Ownership"])
        profession = st.selectbox("Profession", cat_options["Profession"])
        state = st.selectbox("State", cat_options["STATE"])
        city = st.selectbox("City", cat_options["CITY"])

    threshold = st.slider("Decision Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
    submitted = st.form_submit_button("Estimate Default Risk")

if submitted:
    if job_yrs > experience + 1:
        st.warning("Current job tenure is slightly above total experience; double-check inputs before relying on this score.")

    row = pd.DataFrame([{
        "Income": income,
        "Age": age,
        "Experience": experience,
        "CURRENT_JOB_YRS": job_yrs,
        "CURRENT_HOUSE_YRS": house_yrs,
        "Married/Single": marital,
        "House_Ownership": house,
        "Car_Ownership": car,
        "Profession": profession,
        "CITY": city,
        "STATE": state,
    }])

    try:
        prob = float(model.predict_proba(row)[0, 1])
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    flagged = prob >= threshold
    risk_label = "Elevated Risk — Manual Review" if flagged else "Lower Risk — Standard Queue"

    st.metric("Estimated Default Probability", f"{prob:.2%}")
    st.write(f"**Risk Category:** {risk_label}")
