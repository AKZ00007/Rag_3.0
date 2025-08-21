import os
import logging
from typing import List, Dict, Any
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from backend folder
load_dotenv('.env')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GPTService:
    def __init__(self):
        self.api_key = os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        # Configure OpenAI client
        self.client = OpenAI(api_key=self.api_key)
        self.model = "gpt-3.5-turbo"  # You can change to gpt-4 if needed
        logger.info(f"✅ GPT Service initialized with model: {self.model}")

    def generate_teaching_explanation(
        self, 
        topic_content: str, 
        topic_title: str, 
        chapter_title: str
    ) -> Dict[str, Any]:
        """
        Generate AI teaching explanation for a physics topic
        """
        try:
            logger.info(f"🎓 Generating teaching explanation for: {topic_title}")
            
            # Create a comprehensive prompt for physics teaching
            prompt = f"""
            You are an expert physics teacher for Class 11 students. Your task is to explain the topic "{topic_title}" from {chapter_title}.

            CONTEXT FROM TEXTBOOK:
            {topic_content[:2000]}...

            Please provide a CLEAR, ORGANIZED explanation that follows this EXACT format:

            **EXPLANATION:**
            [Write 2-3 clear, simple paragraphs explaining the concept in student-friendly language]

            **KEY POINTS:**
            • [Point 1 - one clear sentence]
            • [Point 2 - one clear sentence]  
            • [Point 3 - one clear sentence]
            • [Point 4 - one clear sentence]

            **EXAMPLES:**
            • [Example 1 - practical, real-world example]
            • [Example 2 - another practical example]

            **RELATED CONCEPTS:**
            • [Related concept 1 - how it connects]
            • [Related concept 2 - another connection]

            **STUDY TIPS:**
            • [Tip 1 - specific advice for understanding]
            • [Tip 2 - another helpful tip]

            IMPORTANT: 
            - Use simple, clear language
            - Keep each point to ONE sentence
            - Make examples practical and relatable
            - Focus on understanding, not memorization
            - Use bullet points (•) for all lists
            """

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert physics teacher who provides clear, organized, and engaging explanations. Always follow the exact format requested."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1000,
                temperature=0.7
            )

            ai_response = response.choices[0].message.content
            logger.info("✅ Teaching explanation generated successfully")

            # Parse the response into structured format
            return self._parse_teaching_response(ai_response, topic_title, chapter_title)

        except Exception as e:
            logger.error(f"❌ Error generating teaching explanation: {str(e)}")
            # Return fallback response
            return self._generate_fallback_teaching(topic_title, chapter_title)

    def generate_physics_analysis(self, complete_prompt: str) -> Dict[str, Any]:
        """
        Generate Physics analysis using the complete instruction prompt
        """
        try:
            logger.info("🔬 Generating Physics analysis with instruction prompt")
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a Physics-focused assistant that follows the exact instruction format provided."},
                    {"role": "user", "content": complete_prompt}
                ],
                max_tokens=2000,
                temperature=0.7
            )

            ai_response = response.choices[0].message.content
            logger.info("✅ Physics analysis generated successfully")

            return {
                "explanation": ai_response,
                "response": ai_response,
                "analysis": ai_response
            }

        except Exception as e:
            logger.error(f"❌ Error generating Physics analysis: {str(e)}")
            return {
                "explanation": "I apologize, but I encountered an error while analyzing this subsection. Please try again.",
                "response": "Error in analysis",
                "analysis": "Error in analysis"
            }

    def generate_question_answer(
        self, 
        question: str, 
        context_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Generate AI answer based on semantic search results
        """
        try:
            logger.info(f"🔍 Generating answer for question: {question}")
            
            # Combine context from relevant chunks
            context_text = "\n\n".join([
                f"From {chunk['chapter']} - {chunk['section']}: {chunk['text'][:300]}"
                for chunk in context_chunks[:3]
            ])

            prompt = f"""
            You are a helpful physics tutor. A student has asked this question:
            "{question}"

            Here is relevant information from the physics textbook:
            {context_text}

            Please provide a CLEAR, ORGANIZED answer that follows this format:

            **ANSWER:**
            [Write 2-3 clear paragraphs directly answering the student's question]

            **KEY POINTS:**
            • [Main point 1 - one clear sentence]
            • [Main point 2 - one clear sentence]
            • [Main point 3 - one clear sentence]

            **EXAMPLES:**
            • [Practical example that helps explain the answer]

            **RELATED CONCEPTS:**
            • [Related physics concept that connects to this answer]

            IMPORTANT:
            - Answer the question directly and clearly
            - Use simple language a Class 11 student can understand
            - Base your answer on the provided textbook context
            - If the context doesn't fully answer the question, say so clearly
            - Use bullet points (•) for all lists
            """

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful physics tutor who provides clear, organized answers based on textbook content. Always follow the exact format requested."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=800,
                temperature=0.5
            )

            ai_answer = response.choices[0].message.content
            logger.info("✅ Question answer generated successfully")

            return {
                "answer": ai_answer,
                "confidence": "high",
                "sources": [chunk['chapter'] for chunk in context_chunks[:3]]
            }

        except Exception as e:
            logger.error(f"❌ Error generating question answer: {str(e)}")
            # Return fallback response
            return self._generate_fallback_answer(question, context_chunks)

    def generate_chapter_question_answer(
        self, 
        question: str, 
        chapter_context: str, 
        chapter_title: str
    ) -> Dict[str, Any]:
        """
        Generate AI answer for chapter-level questions using full chapter context
        """
        try:
            logger.info(f"🎓 Generating chapter answer for: {question} in {chapter_title}")
            
            # Create a comprehensive prompt for chapter-level questions
            prompt = f"""
            You are an expert physics tutor for Class 11 students. A student has asked this question about {chapter_title}:
            "{question}"

            Here is the relevant content from the chapter:
            {chapter_context[:3000]}...

            Please provide a COMPREHENSIVE, ORGANIZED answer that follows this EXACT format:

            **ANSWER:**
            [Write 2-3 clear paragraphs directly answering the student's question using the chapter content]

            **DETAILED EXPLANATION:**
            [Provide additional context and deeper explanation if needed]

            **KEY POINTS:**
            • [Key point 1 - one clear sentence]
            • [Key point 2 - one clear sentence]
            • [Key point 3 - one clear sentence]

            **EXAMPLES:**
            • [Practical example from the chapter content]
            • [Another example if available]

            **RELATED CONCEPTS:**
            • [Related concept mentioned in the chapter]
            • [How this connects to other topics]

            IMPORTANT:
            - Answer the question directly using the chapter content
            - Use simple language a Class 11 student can understand
            - Base your answer on the provided textbook context
            - If the context doesn't fully answer the question, say so clearly
            - Use bullet points (•) for all lists
            - Keep explanations focused and relevant
            """

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert physics tutor who provides clear, comprehensive answers based on textbook chapter content. Always follow the exact format requested."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1200,
                temperature=0.6
            )

            ai_answer = response.choices[0].message.content
            logger.info("✅ Chapter question answer generated successfully")

            # Parse the response into structured format
            return self._parse_chapter_response(ai_answer)

        except Exception as e:
            logger.error(f"❌ Error generating chapter question answer: {str(e)}")
            # Return fallback response
            return self._generate_fallback_chapter_answer(question, chapter_title)

    def generate_quiz_from_chapter(
        self, 
        chapter_context: str, 
        chapter_title: str,
        num_questions: int = 5
    ) -> Dict[str, Any]:
        """
        Generate a quiz with multiple choice questions from chapter content
        """
        try:
            logger.info(f"🎯 Generating quiz for {chapter_title} with {num_questions} questions")
            
            # Create a comprehensive prompt for quiz generation
            prompt = f"""
            You are an expert physics teacher creating a quiz for Class 11 students. Create a quiz based on this chapter content:

            CHAPTER: {chapter_title}
            CONTENT: {chapter_context[:4000]}...

            Please create EXACTLY {num_questions} multiple choice questions that follow this EXACT format:

            **QUESTION 1:**
            [Write a clear, specific question about a key concept from the chapter]

            A) [Option A - plausible but incorrect answer]
            B) [Option B - correct answer]
            C) [Option C - plausible but incorrect answer]
            D) [Option D - plausible but incorrect answer]

            **CORRECT ANSWER:** B
            **EXPLANATION:** [Explain why B is correct and why others are wrong]

            **QUESTION 2:**
            [Write a clear, specific question about a different key concept]

            A) [Option A - plausible but incorrect answer]
            B) [Option B - plausible but incorrect answer]
            C) [Option C - correct answer]
            D) [Option D - plausible but incorrect answer]

            **CORRECT ANSWER:** C
            **EXPLANATION:** [Explain why C is correct and why others are wrong]

            [Continue for all {num_questions} questions...]

            IMPORTANT REQUIREMENTS:
            - Create EXACTLY {num_questions} questions
            - Each question must have 4 options (A, B, C, D)
            - Only ONE option should be correct
            - Make incorrect options plausible but clearly wrong
            - Questions should test understanding, not just memorization
            - Cover different topics from the chapter
            - Use clear, simple language for Class 11 students
            - Include the correct answer and explanation for each question
            - Base all questions on the provided chapter content
            """

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert physics teacher who creates clear, educational multiple choice quizzes. Always follow the exact format requested and create exactly the number of questions specified."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=2000,
                temperature=0.7
            )

            ai_response = response.choices[0].message.content
            logger.info("✅ Quiz generated successfully")

            # Parse the response into structured format
            return self._parse_quiz_response(ai_response, num_questions)

        except Exception as e:
            logger.error(f"❌ Error generating quiz: {str(e)}")
            # Return fallback quiz
            return self._generate_fallback_quiz(chapter_title, num_questions)

    def _parse_teaching_response(
        self, 
        ai_response: str, 
        topic_title: str, 
        chapter_title: str
    ) -> Dict[str, Any]:
        """
        Parse the AI response into structured format
        """
        try:
            # Simple parsing - in production you might want more sophisticated parsing
            lines = ai_response.split('\n')
            
            explanation = ""
            key_points = []
            examples = []
            related_concepts = []
            study_tips = []
            
            current_section = "explanation"
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                    
                if "key point" in line.lower() or "important" in line.lower():
                    current_section = "key_points"
                elif "example" in line.lower():
                    current_section = "examples"
                elif "related" in line.lower() or "connect" in line.lower():
                    current_section = "related_concepts"
                elif "tip" in line.lower() or "study" in line.lower():
                    current_section = "study_tips"
                
                if current_section == "explanation":
                    explanation += line + "\n"
                elif current_section == "key_points" and line.startswith(('•', '-', '*', '1.', '2.', '3.')):
                    key_points.append(line.lstrip('•-*1234567890. '))
                elif current_section == "examples" and line.startswith(('•', '-', '*', '1.', '2.', '3.')):
                    examples.append(line.lstrip('•-*1234567890. '))
                elif current_section == "related_concepts" and line.startswith(('•', '-', '*', '1.', '2.', '3.')):
                    related_concepts.append(line.lstrip('•-*1234567890. '))
                elif current_section == "study_tips" and line.startswith(('•', '-', '*', '1.', '2.', '3.')):
                    study_tips.append(line.lstrip('•-*1234567890. '))

            return {
                "explanation": explanation.strip() or f"🎯 **{topic_title}** - Physics Learning Guide\n\nThis topic from {chapter_title} covers essential physics concepts that build your understanding step by step.",
                "key_points": key_points or ["Understand fundamental principles", "Practice mathematical relationships", "Connect theory to applications"],
                "examples": examples or ["Practical examples from the textbook", "Mathematical problem-solving approaches"],
                "related_concepts": related_concepts or ["Previous topics in this chapter", "Connections to other physics concepts"],
                "study_tips": study_tips or ["Read through the material carefully", "Work through practice problems", "Ask questions when unsure"]
            }

        except Exception as e:
            logger.error(f"❌ Error parsing teaching response: {str(e)}")
            return self._generate_fallback_teaching(topic_title, chapter_title)

    def _generate_fallback_teaching(self, topic_title: str, chapter_title: str) -> Dict[str, Any]:
        """
        Generate fallback teaching response when GPT fails
        """
        return {
            "explanation": f"🎯 **{topic_title}** - Physics Learning Guide\n\nThis topic from {chapter_title} covers essential physics concepts. The material is structured to build your understanding step by step.",
            "key_points": [
                "Understand the fundamental principles",
                "Practice with mathematical relationships", 
                "Connect theory to real-world applications"
            ],
            "examples": [
                "Practical examples from the textbook",
                "Mathematical problem-solving approaches",
                "Real-world physics applications"
            ],
            "related_concepts": [
                "Previous topics in this chapter",
                "Connections to other physics concepts",
                "Advanced topics that build on this foundation"
            ],
            "study_tips": [
                "Read through the material carefully",
                "Work through practice problems",
                "Ask questions when you're unsure"
            ]
        }

    def _generate_fallback_answer(self, question: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate fallback answer when GPT fails
        """
        context_summary = "\n".join([chunk['text'][:200] for chunk in context_chunks[:2]])
        
        return {
            "answer": f"🔍 **Question:** {question}\n\n**Answer:** Based on the physics content, here's what I found:\n\n{context_summary[:300]}...\n\nThe answer involves understanding the fundamental principles we've discussed. Let me break this down:\n\n• **Key Point 1:** Explanation related to your question\n• **Key Point 2:** Additional context and details\n• **Key Point 3:** Practical implications\n\n**Related Concepts:** This connects to other topics in physics, particularly...\n\nFeel free to ask follow-up questions for more specific details!",
            "confidence": "medium",
            "sources": [chunk['chapter'] for chunk in context_chunks[:2]]
        }

    def _generate_fallback_chapter_answer(self, question: str, chapter_title: str) -> Dict[str, Any]:
        """
        Generate fallback chapter answer when GPT fails
        """
        return {
            "answer": f"🎓 **Chapter Answer for {chapter_title}:**\n\n**Question:** {question}\n\n**Answer:** Based on the chapter content, here's what I found:\n\nThe chapter content is quite extensive, but I can provide a general overview. The chapter covers fundamental concepts and applications of physics. The material is designed to build your understanding step by step. The answer to your question involves understanding the key concepts and their practical applications. Let me break this down:\n\n• **Key Point 1:** General explanation of the chapter's main topic\n• **Key Point 2:** Practical applications and relevance\n• **Key Point 3:** How this connects to other physics topics\n\n**Examples:** This chapter provides many practical examples that help illustrate the concepts. The answer to your question likely involves one of these examples or a related concept.\n\n**Related Concepts:** This connects to other physics topics, particularly...\n\nFeel free to ask follow-up questions for more specific details!",
            "confidence": "medium",
            "sources": [f"Chapter: {chapter_title}"]
        }

    def _parse_chapter_response(self, ai_response: str) -> Dict[str, Any]:
        """
        Parse the AI response for chapter-level questions into structured format
        """
        try:
            # Simple parsing - in production you might want more sophisticated parsing
            lines = ai_response.split('\n')
            
            answer = ""
            detailed_explanation = ""
            key_points = []
            examples = []
            related_concepts = []
            
            current_section = "answer"
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                    
                if "answer" in line.lower():
                    current_section = "answer"
                elif "detailed explanation" in line.lower():
                    current_section = "detailed_explanation"
                elif "key point" in line.lower():
                    current_section = "key_points"
                elif "example" in line.lower():
                    current_section = "examples"
                elif "related" in line.lower() or "connect" in line.lower():
                    current_section = "related_concepts"
                
                if current_section == "answer":
                    answer += line + "\n"
                elif current_section == "detailed_explanation":
                    detailed_explanation += line + "\n"
                elif current_section == "key_points" and line.startswith(('•', '-', '*', '1.', '2.', '3.')):
                    key_points.append(line.lstrip('•-*1234567890. '))
                elif current_section == "examples" and line.startswith(('•', '-', '*', '1.', '2.', '3.')):
                    examples.append(line.lstrip('•-*1234567890. '))
                elif current_section == "related_concepts" and line.startswith(('•', '-', '*', '1.', '2.', '3.')):
                    related_concepts.append(line.lstrip('•-*1234567890. '))

            return {
                "answer": answer.strip() or "The answer to your question is not fully covered by the chapter content. The material is quite extensive, and I can provide a general overview. The chapter covers fundamental concepts and applications of physics. The material is designed to build your understanding step by step. The answer to your question likely involves understanding the key concepts and their practical applications.",
                "detailed_explanation": detailed_explanation.strip() or "",
                "key_points": key_points or ["General explanation of the chapter's main topic", "Practical applications and relevance", "How this connects to other physics topics"],
                "examples": examples or ["General examples from the chapter", "Practical applications and relevance"],
                "related_concepts": related_concepts or ["General related concepts", "Practical applications and relevance"]
            }

        except Exception as e:
            logger.error(f"❌ Error parsing chapter response: {str(e)}")
            return self._generate_fallback_chapter_answer(question, chapter_title)

    def _parse_quiz_response(self, ai_response: str, num_questions: int) -> Dict[str, Any]:
        """
        Parse the AI response for quiz generation into structured format
        """
        try:
            questions = []
            current_question_index = 1
            
            for i in range(0, len(ai_response), 2000): # Process in chunks to avoid token limits
                chunk = ai_response[i:i+2000]
                lines = chunk.split('\n')
                
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                        
                    if f"**QUESTION {current_question_index}:" in line:
                        question_text = line.replace(f"**QUESTION {current_question_index}:", "").strip()
                        questions.append({"question": question_text, "options": [], "correct_answer": "", "explanation": ""})
                        
                    elif "A)" in line:
                        questions[-1]["options"].append(line.replace("A)", "").strip())
                    elif "B)" in line:
                        questions[-1]["options"].append(line.replace("B)", "").strip())
                    elif "C)" in line:
                        questions[-1]["options"].append(line.replace("C)", "").strip())
                    elif "D)" in line:
                        questions[-1]["options"].append(line.replace("D)", "").strip())
                        
                    elif f"**CORRECT ANSWER:**" in line:
                        questions[-1]["correct_answer"] = line.replace(f"**CORRECT ANSWER:**", "").strip()
                        
                    elif f"**EXPLANATION:**" in line:
                        questions[-1]["explanation"] = line.replace(f"**EXPLANATION:**", "").strip()
                        
                    if current_question_index == num_questions:
                        break
                    current_question_index += 1

            return {
                "questions": questions,
                "total_questions": num_questions
            }

        except Exception as e:
            logger.error(f"❌ Error parsing quiz response: {str(e)}")
            return {"questions": [], "total_questions": num_questions}

    def _generate_fallback_quiz(self, chapter_title: str, num_questions: int) -> Dict[str, Any]:
        """
        Generate fallback quiz response when GPT fails
        """
        return {
            "questions": [{"question": "Could not generate quiz questions.", "options": ["A) No", "B) No", "C) No", "D) No"], "correct_answer": "A", "explanation": "The AI failed to generate quiz questions."} for _ in range(num_questions)],
            "total_questions": num_questions
        }

    def test_connection(self) -> bool:
        """
        Test if GPT API is working
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": "Hello! Please respond with 'GPT connection successful' if you can see this message."}
                ],
                max_tokens=10
            )
            result = response.choices[0].message.content
            logger.info(f"✅ GPT connection test successful: {result}")
            return True
        except Exception as e:
            logger.error(f"❌ GPT connection test failed: {str(e)}")
            return False
