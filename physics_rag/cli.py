"""
Command-line interface for Physics RAG Library
"""

import argparse
import sys
import os
from pathlib import Path

# Add the parent directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from physics_rag import PhysicsRAG

def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description="Physics RAG Library - Command Line Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  physics-rag explain "momentum" --level beginner
  physics-rag quiz "Newton's Laws" --questions 5
  physics-rag answer "What is force?"
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Explain command
    explain_parser = subparsers.add_parser('explain', help='Explain a physics concept')
    explain_parser.add_argument('concept', help='Concept to explain')
    explain_parser.add_argument('--level', choices=['beginner', 'intermediate', 'advanced'], 
                               default='intermediate', help='Difficulty level')
    
    # Quiz command
    quiz_parser = subparsers.add_parser('quiz', help='Generate a quiz')
    quiz_parser.add_argument('topic', help='Topic for the quiz')
    quiz_parser.add_argument('--questions', type=int, default=5, help='Number of questions')
    
    # Answer command
    answer_parser = subparsers.add_parser('answer', help='Answer a question')
    answer_parser.add_argument('question', help='Question to answer')
    
    # Process command
    process_parser = subparsers.add_parser('process', help='Process a textbook file')
    process_parser.add_argument('file', help='Path to the textbook file')
    process_parser.add_argument('--create-kb', action='store_true', 
                               help='Create knowledge base after processing')
    
    # Search command
    search_parser = subparsers.add_parser('search', help='Search the knowledge base')
    search_parser.add_argument('query', help='Search query')
    search_parser.add_argument('--limit', type=int, default=5, help='Maximum number of results')
    
    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Get knowledge base statistics')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        # Initialize PhysicsRAG
        rag = PhysicsRAG()
        
        if args.command == 'explain':
            result = rag.explain_concept(args.concept, args.level)
            print(f"\n📖 Explanation for '{args.concept}' ({args.level} level):")
            print("=" * 60)
            print(result['explanation'])
            print("\n🔑 Key Points:")
            for point in result['key_points']:
                print(f"  • {point}")
            print("\n💡 Study Tips:")
            for tip in result['study_tips']:
                print(f"  • {tip}")
        
        elif args.command == 'quiz':
            result = rag.generate_quiz(args.topic, args.questions)
            print(f"\n🎯 Quiz for '{args.topic}':")
            print("=" * 60)
            for i, question in enumerate(result.get('questions', []), 1):
                print(f"\nQuestion {i}: {question.get('question', 'N/A')}")
                for j, option in enumerate(question.get('options', []), 1):
                    print(f"  {chr(64+j)}) {option}")
                print(f"  Correct Answer: {question.get('correct_answer', 'N/A')}")
                print(f"  Explanation: {question.get('explanation', 'N/A')}")
        
        elif args.command == 'answer':
            result = rag.answer_question(args.question)
            print(f"\n🎓 Answer to: {args.question}")
            print("=" * 60)
            print(result['answer'])
            print(f"\nConfidence: {result['confidence']}")
            if result['sources']:
                print(f"Sources: {', '.join(result['sources'])}")
        
        elif args.command == 'process':
            if not Path(args.file).exists():
                print(f"❌ File not found: {args.file}")
                return
            
            result = rag.load_textbook(args.file)
            print(f"\n📚 Processed: {result['title']}")
            print(f"   Total chunks: {result['total_chunks']}")
            
            if args.create_kb:
                success = rag.create_knowledge_base(result)
                if success:
                    print("✅ Knowledge base created successfully")
                else:
                    print("❌ Failed to create knowledge base")
        
        elif args.command == 'search':
            results = rag.search_content(args.query, args.limit)
            print(f"\n🔍 Search results for: {args.query}")
            print("=" * 60)
            for i, result in enumerate(results, 1):
                print(f"\n{i}. Score: {result.get('score', 'N/A'):.3f}")
                print(f"   Title: {result.get('payload', {}).get('section_title', 'N/A')}")
                print(f"   Text: {result.get('payload', {}).get('text', 'N/A')[:200]}...")
        
        elif args.command == 'stats':
            stats = rag.get_statistics()
            print(f"\n📊 Knowledge Base Statistics:")
            print("=" * 40)
            print(f"Total chunks: {stats['total_chunks']}")
            print(f"Collection: {stats['collection_name']}")
            print(f"Vector size: {stats['vector_size']}")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
