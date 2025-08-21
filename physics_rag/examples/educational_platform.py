"""
Educational Platform Integration Example
Shows how to integrate Physics RAG Library into an educational platform
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_rag.core.config import Config
from physics_rag.processors.chunking import CustomTextSplitter
from physics_rag.processors.keywords import AutomaticKeywordExtractor
from physics_rag.vector_store import QdrantPhysicsService
from physics_rag.ai_services import GPTService

class EducationalPlatform:
    """Example educational platform that uses Physics RAG Library"""
    
    def __init__(self):
        """Initialize the educational platform"""
        self.config = Config()
        self.chunker = CustomTextSplitter(chunk_size=1000, chunk_overlap=200)
        self.keyword_extractor = AutomaticKeywordExtractor()
        self.qdrant_service = QdrantPhysicsService()
        self.gpt_service = GPTService()
        
        # Initialize vector database
        self.qdrant_service.create_collection_if_not_exists()
        
    def load_course_content(self, content: str, course_title: str) -> dict:
        """
        Load course content into the system
        
        Args:
            content: Course text content
            course_title: Title of the course
            
        Returns:
            Dictionary with processing results
        """
        print(f"📚 Loading course: {course_title}")
        
        # Step 1: Chunk the content
        chunks = self.chunker.split_text(content)
        print(f"   Created {len(chunks)} chunks")
        
        # Step 2: Process each chunk
        processed_chunks = []
        for i, chunk in enumerate(chunks):
            # Extract keywords
            keywords_result = self.keyword_extractor.extract_keywords_from_chunk(chunk)
            
            # Create chunk metadata
            chunk_data = {
                'chunk_id': f"{course_title.lower().replace(' ', '_')}_chunk_{i}",
                'text': chunk,
                'course_title': course_title,
                'keywords': keywords_result['keywords'],
                'keyword_scores': keywords_result['keyword_scores']
            }
            
            processed_chunks.append(chunk_data)
        
        print(f"   Processed {len(processed_chunks)} chunks with keywords")
        return {
            'course_title': course_title,
            'total_chunks': len(processed_chunks),
            'chunks': processed_chunks
        }
    
    def answer_student_question(self, question: str, course_title: str = None) -> dict:
        """
        Answer a student's question using AI
        
        Args:
            question: Student's question
            course_title: Optional course title to filter content
            
        Returns:
            Dictionary with answer and metadata
        """
        print(f"🎓 Answering question: {question}")
        
        try:
            # For this example, we'll use a simple approach
            # In a real implementation, you'd search the vector database
            
            # Generate AI answer
            answer = self.gpt_service.generate_question_answer(
                question=question,
                context_chunks=[{
                    'chapter': course_title or 'Physics',
                    'section': 'General Physics',
                    'text': 'Physics is the study of matter, energy, and their interactions.'
                }]
            )
            
            return {
                'question': question,
                'answer': answer['answer'],
                'confidence': answer['confidence'],
                'sources': answer['sources']
            }
            
        except Exception as e:
            return {
                'question': question,
                'answer': f"Sorry, I encountered an error: {str(e)}",
                'confidence': 'low',
                'sources': []
            }
    
    def generate_quiz(self, topic: str, num_questions: int = 5) -> dict:
        """
        Generate a quiz for a specific topic
        
        Args:
            topic: Topic to generate quiz for
            num_questions: Number of questions to generate
            
        Returns:
            Dictionary with quiz questions
        """
        print(f"🎯 Generating quiz for: {topic}")
        
        try:
            # Sample context for the topic
            context = f"""
            {topic} is an important concept in physics. It involves understanding 
            fundamental principles and their applications. Students should be able 
            to explain the basic concepts and solve related problems.
            """
            
            quiz = self.gpt_service.generate_quiz_from_chapter(
                chapter_context=context,
                chapter_title=topic,
                num_questions=num_questions
            )
            
            return quiz
            
        except Exception as e:
            return {
                'questions': [],
                'total_questions': num_questions,
                'error': str(e)
            }
    
    def explain_concept(self, concept: str, difficulty_level: str = "intermediate") -> dict:
        """
        Explain a physics concept at a specific difficulty level
        
        Args:
            concept: Concept to explain
            difficulty_level: Difficulty level (beginner, intermediate, advanced)
            
        Returns:
            Dictionary with explanation
        """
        print(f"📖 Explaining concept: {concept} ({difficulty_level} level)")
        
        try:
            explanation = self.gpt_service.generate_teaching_explanation(
                topic_content=f"Explain {concept} at {difficulty_level} level",
                topic_title=concept,
                chapter_title="Physics Concepts"
            )
            
            return {
                'concept': concept,
                'difficulty_level': difficulty_level,
                'explanation': explanation['explanation'],
                'key_points': explanation['key_points'],
                'examples': explanation['examples'],
                'study_tips': explanation['study_tips']
            }
            
        except Exception as e:
            return {
                'concept': concept,
                'difficulty_level': difficulty_level,
                'error': str(e)
            }

def main():
    """Example usage of the educational platform"""
    
    # Initialize the platform
    platform = EducationalPlatform()
    
    # Sample course content
    course_content = """
    Newton's Laws of Motion are fundamental principles in physics that describe the relationship 
    between forces acting on a body and the motion of that body. They were first formulated by 
    Sir Isaac Newton in his work "Philosophiæ Naturalis Principia Mathematica" in 1687.
    
    Newton's First Law (Law of Inertia): An object at rest stays at rest and an object in motion 
    stays in motion with the same speed and in the same direction unless acted upon by an unbalanced force.
    
    Newton's Second Law (Law of Acceleration): The acceleration of an object is directly proportional 
    to the net force acting on it and inversely proportional to its mass. F = ma.
    
    Newton's Third Law (Law of Action-Reaction): For every action, there is an equal and opposite reaction.
    """
    
    print("🎓 Educational Platform Integration Example")
    print("=" * 60)
    
    # Load course content
    course_data = platform.load_course_content(course_content, "Newton's Laws")
    
    # Answer a student question
    question = "What is Newton's Second Law?"
    answer = platform.answer_student_question(question, "Newton's Laws")
    print(f"\nQ: {answer['question']}")
    print(f"A: {answer['answer'][:200]}...")
    
    # Generate a quiz
    quiz = platform.generate_quiz("Newton's Laws", 3)
    print(f"\n📝 Generated quiz with {len(quiz.get('questions', []))} questions")
    
    # Explain a concept
    explanation = platform.explain_concept("Momentum", "beginner")
    print(f"\n📚 Concept explanation: {explanation['concept']}")
    print(f"   Key points: {len(explanation.get('key_points', []))}")
    
    print("\n✅ Educational platform example completed!")

if __name__ == "__main__":
    main()
