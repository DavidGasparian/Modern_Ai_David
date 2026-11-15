def chunker(input_data, chunk_size):
    """Разбивает строку на чанки по chunk_size слов."""
    words = input_data.split(' ')
    return [' '.join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]
