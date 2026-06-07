from langchain_community.document_loaders import PyPDFLoader,DirectoryLoader

# loader = PyPDFLoader('E:\Test\prtc2\dl-curriculum.pdf')

# docs = loader.load()

# print(len(docs))

# print(docs[0].page_content)
# print(docs[1].metadata)



loader = DirectoryLoader(
    path=r'E:\Test\prtc2\7.RAG component\books',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)

docs = loader.load()
print(len(docs))
print(docs[202])
# docs = loader.lazy_loadload()  # load one after the other
# for document in docs:
#     print(document.metadata)
