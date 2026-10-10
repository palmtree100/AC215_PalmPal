# PalmPal
Harvard AC215-E115 Final Project - Team PalmPal

PALM PAL
 

Title and Authors
•	Title: PalmPal
•	Authors: Yankai Su, William Feng (Team: PalmPal)
•	Contact: William Feng <william_feng@hms.harvard.edu>; Yankai Su <musa.ysu@gmail.com>

Background and Motivation
Palm trees (family Arecaceae) represent one of the most ecologically resilient and economically significant plant families on Earth. Renowned for their aesthetic appeal and architectural utility in landscaping and scenery, palm dates serve as vital economic lifelines and a nutrient-dense food source. However, navigating complex botanical data to identify their diverse species, seeds (dates), and cultivation needs remains difficult for non-experts. This project aims to develop an educational and facilitating tool that leverages LLMs, ML, computer vision, and database technologies.
The tool is intended for a range of stakeholders who today must navigate scattered and highly technical resources to identify palms and understand how to care for them. These stakeholders include students and educators learning botany, hobbyist and professional growers, landscapers and nursery staff, date farmers, and conservationists. The project is also motivated by our own interest in applying modern AI methods to a domain that is visually rich, economically important, and globally distributed.

Problem Statement (short)
Develop an educational and facilitating tool that can identify various species of palm trees and interactively provide botanical information, utilizing LLMs, ML, computer vision, and database technologies.

Data Sources
•	Source: Online open-source specialized botanical databases and indexes for palm trees, like Palmweb (Palms of the World Online) for authoritative taxonomy and species descriptions; open biodiversity image repositories such as iNaturalist and Pl@ntNet / PlantNet-300K; and field-collected pictures.
•	Description: Palm trees botanical information, including images, species, classifications, distribution maps, and seeds (dates).
•	Key attributes: High-resolution images, species, classifications, location, and general description.
•	Relevance: Essential for accurate species identification and information delivery, using data embedding, an LLM chatbot, agents, and ML models. 
•	Data quality concerns: Some label values from different data sources possibly have discrepancy, so data preprocessing and taxonomy reconciliation might be needed to cleanse data.

Scope, Objectives, and Preliminary Design
•	Scope: Species identification via image recognition/ML; interactive educational support via LLM/Chatbot.
•	Objectives:
1.	Collect and preprocess a diverse dataset of palm tree images (with species, classifications, locations, and general descriptions).
2.	Embed preprocessed data into vector DB; key attributes might be also saved into RDB to improve performance 
3.	Develop a ML model to identify palm tree species.
4.	Web based UI: 1) Take and upload pictures of palm trees; 2) AI assistant bot to interactively identify palm trees and provide info; 3) facilitating panel to browse data files, etc.
5.	Scalable backend to handle multiple concurrent users 
6.	Following course approach to develop and deploy using Docker containers
•	Success metrics: target of >85% species-classification accuracy on a held-out test set; chatbot answers grounded in retrieved sources (assessed by manual relevance and factual-accuracy checks); and stable response latency under simulated concurrent load
•	Preliminary Design
 
*Diagram drafted with assistance from ChatGPT.
Minimum Components for a Good Project
•	Large scale data: Varied dataset of palm tree images from multiple sources.
•	Scalability: Backend must support multiple users simultaneously.
•	Complex models: Build a ML model for species recognition.
•	Computationally expensive inference: Vision-model inference for species recognition and embedding generation over a large image corpus are compute-intensive; a vector DB keeps query-time retrieval efficient and bounds the context sent to the LLM.

Learning Emphasis
Practice course approach to build an end to end project utilizing data embedding, LLMs, chat bot, agents, ML models, Docker.

Application Mock Design
•	UI function 1: Camera interface for capturing palm tree images.
•	UI function 2: Chatbot interface to provide educational information.
•	UI function 3: Other facilitating functions, like data folder/file browser.
 
*Mock-up drafted with assistance from ChatGPT.
Research and Development	
[1] https://palmweb.org/ 
Palmweb (Palms of the World Online): Run by international palm diversity experts, this is the most authoritative public database available.
[2] https://palmseedlings.com/species/
A highly specialized digital visual archive. It meticulously charts the complete lifecycle of different palms.
[3] Ferreira et al. (2020) Individual tree detection and species classification of Amazonian palms using UAV images and deep learning. Forest Ecology and Management, 475, 118397.

Fun Factor
Both project members love plants, so being able to apply ML techniques to plant classification will hopefully be fun and enjoyable!

Limitations and Risks
•	Fine-grained identification: Many palm species look highly similar, so identifying a species from a single user photo is error-prone, especially without flowers, fruit, or scale cues.
•	Data quality and imbalance: Rare species may have few images, and labels or taxonomy can conflict across sources, requiring careful cleaning and reconciliation.
•	LLM hallucination: The chatbot may produce inaccurate botanical facts; we mitigate this by grounding responses in retrieved, sourced data (RAG).
•	Scope and resources: Training, hosting, and scaling within the course timeline and compute/budget limits may constrain dataset size and model complexity.

Tentative Milestones
•	MS1 (due 9/29):
o	Project proposal
•	MS2 (due 10/20):
o	Overall design; 
o	Data collection and preprocessing; 
o	Data embedding
•	MS3 (due 11/12): 
o	ML model development for palm tree identifying; 
o	UI design and develop
•	MS4 (due 12/01): 
o	Scalable backend design and develop; 
o	Integrate all components, end to end test, deploy
•	MS5 (due 12/11): 
o	Report, presentation, demo											
