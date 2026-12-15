
import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Read Groq API key
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# Page configuration
st.set_page_config(
    page_title="Crop Yield Advisory Assistant",
    page_icon="🌾",
    layout="wide"
)

# Application title
st.title("🌾 Crop Yield Advisory Assistant")

st.write(
    "Welcome! This application helps agriculture officers "
    "analyze crop yields and identify farms needing attention."
)

# Load sample dataset
try:
    df = pd.read_csv("data/crop_yield.csv")

    # Check required columns
    required_columns = [
        "farm_id", "district", "crop", "season",
        "rainfall_mm", "fertilizer_kg", "yield_qtl"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        st.error(f"Missing columns: {missing_columns}")
        st.stop()

    if df.empty:
        st.error("The dataset is empty.")
        st.stop()

    st.success("Crop dataset loaded successfully!")

    # Display dataset
    st.subheader("Farm Dataset")
    st.dataframe(df)

    # Display total farms
    st.metric("Total Farms", len(df))

    # Average yield by crop
    st.subheader("Average Yield by Crop")

    crop_average = (
        df.groupby("crop")["yield_qtl"].mean().reset_index()
    )
    crop_average.columns = ["Crop", "Average Yield (QTL)"]

    st.dataframe(crop_average)

    # Average yield by district
    st.subheader("Average Yield by District")

    district_average = (
        df.groupby("district")["yield_qtl"].mean().reset_index()
    )
    district_average.columns = ["District", "Average Yield (QTL)"]

    st.dataframe(district_average)

    # District comparison chart
    st.subheader("District Yield Comparison")

    st.bar_chart(
        district_average,
        x="District",
        y="Average Yield (QTL)"
    )

    # Identify low-yield farms
    st.subheader("Low-Yield Farm Identification")

    df["district_avg_yield"] = (
        df.groupby("district")["yield_qtl"].transform("mean")
    )

    df["minimum_expected_yield"] = (
        df["district_avg_yield"] * 0.80
    )

    low_yield_farms = df[
        df["yield_qtl"] < df["minimum_expected_yield"]
    ]

    st.write(
        "Farms producing below 80% of their district average:"
    )

    st.dataframe(
        low_yield_farms[
            [
                "farm_id", "district", "crop",
                "yield_qtl", "district_avg_yield"
            ]
        ]
    )

    st.metric("Low-Yield Farms", len(low_yield_farms))

    # AI-powered farm advisory
    st.subheader("AI Crop Advisory")

    if not low_yield_farms.empty:

        selected_farm_id = st.selectbox(
            "Select a low-yield farm",
            low_yield_farms["farm_id"].tolist()
        )

        selected_language = st.selectbox(
            "Select advisory language",
            ["Tamil", "Hindi"]
        )

        if st.button("Generate AI Advisory"):

            if client is None:
                st.error(
                    "Groq API key not found. Check your .env file."
                )

            else:
                try:
                    farm = low_yield_farms[
                        low_yield_farms["farm_id"] == selected_farm_id
                    ].iloc[0]

                    farm_details = (
                        f"Farm ID: {farm['farm_id']}\n"
                        f"District: {farm['district']}\n"
                        f"Crop: {farm['crop']}\n"
                        f"Season: {farm['season']}\n"
                        f"Rainfall: {farm['rainfall_mm']} mm\n"
                        f"Fertilizer: {farm['fertilizer_kg']} kg\n"
                        f"Farm yield: {farm['yield_qtl']} QTL\n"
                        f"District average: "
                        f"{farm['district_avg_yield']:.2f} QTL"
                    )

                    # Generate English advisory
                    response = client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are an agricultural data advisory assistant. "
                                    "Use only the supplied farm data. "
                                    "Describe observations and comparisons, "
                                    "not definite causes. "
                                    "Do not recommend pesticides, doses, treatments, "
                                    "or changes to fertilizer or irrigation. "
                                    "State that the data alone cannot establish "
                                    "the cause of low yield. "
                                    "Include three questions to ask the farmer."
                                )
                            },
                            {
                                "role": "user",
                                "content": farm_details
                            }
                        ],
                        temperature=0.3,
                        max_completion_tokens=500
                    )

                    advisory = response.choices[0].message.content

                    if advisory:

                        # Translate advisory
                        translation_response = (
                            client.chat.completions.create(
                                model="openai/gpt-oss-120b",
                                messages=[
                                    {
                                        "role": "system",
                                        "content": (
                                            f"Translate this advisory into "
                                            f"{selected_language}. "
                                            "Preserve the exact meaning and numbers. "
                                            "Do not add new information."
                                        )
                                    },
                                    {
                                        "role": "user",
                                        "content": advisory
                                    }
                                ],
                                temperature=0.1,
                                max_completion_tokens=500
                            )
                        )

                        translated_advisory = (
                            translation_response.choices[0].message.content
                        )

                        # Display both languages
                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("### English Advisory")
                            st.write(advisory)

                        with col2:
                            st.markdown(
                                f"### {selected_language} Advisory"
                            )

                            if translated_advisory:
                                st.write(translated_advisory)
                            else:
                                st.warning("Translation was empty.")

                    else:
                        st.warning(
                            "The AI returned an empty advisory."
                        )

                except Exception as e:
                    st.error(
                        f"Unable to generate advisory: {e}"
                    )

    else:
        st.info("No low-yield farms were identified in this dataset.")

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
