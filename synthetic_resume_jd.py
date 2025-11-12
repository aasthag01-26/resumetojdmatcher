import pandas as pd
import csv

data = [
    # Positive matches
    ("Python developer with 2 years of experience in backend APIs using Flask and PostgreSQL.",
     "Hiring backend developer skilled in Python, Flask, and databases.", 1),
    ("Frontend engineer experienced in HTML, CSS, JavaScript, and React.",
     "Looking for frontend web developer with React skills.", 1),
    ("Data analyst skilled in Tableau, Excel, and SQL queries.",
     "Hiring data analyst proficient in SQL and data visualization.", 1),
    ("Machine learning enthusiast with experience in TensorFlow and Scikit-learn.",
     "Seeking ML engineer with knowledge of deep learning frameworks.", 1),
    ("Software engineer experienced in Java and Spring Boot.",
     "Looking for Java backend developer with Spring Boot expertise.", 1),
    ("Full stack developer with Node.js, MongoDB, and Express experience.",
     "Hiring MERN stack developer for backend and API integration.", 1),
    ("Internship experience in cybersecurity, vulnerability testing, and ethical hacking.",
     "Hiring intern for cybersecurity and penetration testing.", 1),
    ("Content writer with SEO optimization and blog management experience.",
     "Looking for creative content writer for blogs and website articles.", 1),
    ("UI/UX designer experienced in Figma and Adobe XD.",
     "Hiring UI designer familiar with wireframing and prototyping tools.", 1),
    ("Data scientist with Python, Pandas, and Matplotlib experience.",
     "Looking for data scientist to work on model development using Python.", 1),

    # Negative matches
    ("Mechanical engineer with AutoCAD and SolidWorks skills.",
     "Hiring digital marketer familiar with SEO and content strategy.", 0),
    ("Teacher with 5 years of classroom experience.",
     "Looking for software engineer experienced in React.js and Node.js.", 0),
    ("Doctor with specialization in internal medicine.",
     "Hiring AI research assistant with experience in TensorFlow.", 0),
    ("Civil engineer skilled in structure design and AutoCAD.",
     "Looking for HR manager experienced in talent acquisition.", 0),
    ("Chef with expertise in Italian cuisine and bakery.",
     "Hiring backend Python developer for RESTful API design.", 0),
    ("Nurse with hospital management experience.",
     "Looking for game developer skilled in Unity and C#.", 0),
    ("Fashion designer with 3 years of experience in textile patterns.",
     "Hiring data engineer proficient in Hadoop and Spark.", 0),
    ("Sales executive with marketing background.",
     "Looking for robotics engineer experienced in ROS.", 0),
    ("Bank clerk experienced in loans and account management.",
     "Hiring software developer for web application design.", 0),
    ("Law student with experience in legal drafting.",
     "Looking for graphic designer with Adobe Illustrator experience.", 0),
]

df = pd.DataFrame(data, columns=["resume_text", "jd_text", "label"])
df.to_csv("synthetic_resume_jd.csv", index=False, quoting=csv.QUOTE_ALL)
print("✅ Synthetic dataset recreated successfully!")
print(df.head())
