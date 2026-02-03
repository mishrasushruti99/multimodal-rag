"""
Command-line interface for Multimodal RAG System
"""
import argparse
import sys
from pathlib import Path
from typing import Optional
import json

from rag_system import MultimodalRAG
import config


def print_results(results, show_content: bool = True):
    """Print search results in a formatted way"""
    if not results:
        print("\nNo results found.")
        return
    
    print(f"\n{'='*80}")
    print(f"Found {len(results)} results")
    print(f"{'='*80}\n")
    
    for i, result in enumerate(results, 1):
        print(f"Result {i}:")
        print(f"  Source: {result['metadata'].get('source', 'Unknown')}")
        print(f"  Similarity: {result['similarity']:.4f}")
        print(f"  Type: {result['metadata'].get('type', 'Unknown')}")
        
        if show_content and result['content']:
            content = result['content']
            if len(content) > 200:
                content = content[:200] + "..."
            print(f"  Content: {content}")
        
        print()


def index_command(args):
    """Handle index command"""
    rag = MultimodalRAG()
    
    if args.directory:
        print(f"Indexing directory: {args.directory}")
        result = rag.index_directory(args.directory)
        print(f"\nIndexing complete!")
        print(f"Total files: {result['total_files']}")
        print(f"Successful: {result['successful']}")
        print(f"Failed: {result['failed']}")
    
    elif args.file:
        print(f"Indexing file: {args.file}")
        result = rag.index_document(args.file)
        print(f"\n{result['message']}")
        print(f"Chunks indexed: {result['chunks_indexed']}")
    
    else:
        print("Error: Specify either --file or --directory")
        sys.exit(1)


def search_command(args):
    """Handle search command"""
    rag = MultimodalRAG()
    
    print(f"Searching for: '{args.query}'")
    print(f"Search type: {args.type}")
    print(f"Top K: {args.top_k}\n")
    
    results = rag.search(
        query=args.query,
        search_type=args.type,
        top_k=args.top_k
    )
    
    print_results(results, show_content=not args.no_content)
    
    # Optionally save results
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to: {args.output}")


def context_command(args):
    """Handle context command"""
    rag = MultimodalRAG()
    
    context = rag.get_context(
        query=args.query,
        search_type=args.type,
        top_k=args.top_k
    )
    
    print(f"\n{'='*80}")
    print("RETRIEVED CONTEXT")
    print(f"{'='*80}\n")
    print(context)
    
    if args.output:
        with open(args.output, 'w') as f:
            f.write(context)
        print(f"\nContext saved to: {args.output}")


def stats_command(args):
    """Handle stats command"""
    rag = MultimodalRAG()
    
    stats = rag.get_stats()
    
    print(f"\n{'='*80}")
    print("SYSTEM STATISTICS")
    print(f"{'='*80}\n")
    
    print("Vector Database:")
    for key, value in stats['vector_database'].items():
        print(f"  {key}: {value}")
    
    print("\nModels:")
    for key, value in stats['models'].items():
        print(f"  {key}: {value}")
    
    print("\nConfiguration:")
    for key, value in stats['config'].items():
        print(f"  {key}: {value}")


def delete_command(args):
    """Handle delete command"""
    rag = MultimodalRAG()
    
    result = rag.delete_document(args.source)
    print(result['message'])


def reset_command(args):
    """Handle reset command"""
    if not args.confirm:
        response = input("Are you sure you want to reset the database? (yes/no): ")
        if response.lower() != 'yes':
            print("Reset cancelled.")
            return
    
    rag = MultimodalRAG(reset_db=True)
    print("Database reset complete!")


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Multimodal RAG System - Command Line Interface"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Index command
    index_parser = subparsers.add_parser('index', help='Index documents')
    index_parser.add_argument('--file', type=str, help='File to index')
    index_parser.add_argument('--directory', type=str, help='Directory to index')
    index_parser.set_defaults(func=index_command)
    
    # Search command
    search_parser = subparsers.add_parser('search', help='Search for documents')
    search_parser.add_argument('query', type=str, help='Search query')
    search_parser.add_argument('--type', type=str, default='text',
                              choices=['text', 'image', 'multimodal'],
                              help='Search type')
    search_parser.add_argument('--top-k', type=int, default=5,
                              help='Number of results')
    search_parser.add_argument('--no-content', action='store_true',
                              help='Hide content in results')
    search_parser.add_argument('--output', type=str,
                              help='Save results to file')
    search_parser.set_defaults(func=search_command)
    
    # Context command
    context_parser = subparsers.add_parser('context', help='Get RAG context')
    context_parser.add_argument('query', type=str, help='Query for context')
    context_parser.add_argument('--type', type=str, default='text',
                               choices=['text', 'image', 'multimodal'],
                               help='Search type')
    context_parser.add_argument('--top-k', type=int, default=3,
                               help='Number of context items')
    context_parser.add_argument('--output', type=str,
                               help='Save context to file')
    context_parser.set_defaults(func=context_command)
    
    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Show system statistics')
    stats_parser.set_defaults(func=stats_command)
    
    # Delete command
    delete_parser = subparsers.add_parser('delete', help='Delete a document')
    delete_parser.add_argument('source', type=str, help='Source path to delete')
    delete_parser.set_defaults(func=delete_command)
    
    # Reset command
    reset_parser = subparsers.add_parser('reset', help='Reset the database')
    reset_parser.add_argument('--confirm', action='store_true',
                             help='Skip confirmation prompt')
    reset_parser.set_defaults(func=reset_command)
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Execute command
    args.func(args)


if __name__ == "__main__":
    main()
