"""Unit tests for the PubMed XML parser."""
import pytest
from ingest.parser import iter_articles_from_xml

SAMPLE_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2024//EN"
  "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_240101.dtd">
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation Status="MEDLINE" Owner="NLM">
      <PMID Version="1">12345678</PMID>
      <Article PubModel="Print">
        <ArticleTitle>Metformin and renal function in type 2 diabetes.</ArticleTitle>
        <Abstract>
          <AbstractText>
            Background: Metformin is the first-line treatment for type 2 diabetes.
            We investigated its effects on renal function in a cohort of 500 patients.
          </AbstractText>
          <AbstractText Label="CONCLUSIONS">
            Metformin was safe and effective in patients with mild to moderate renal impairment.
          </AbstractText>
        </Abstract>
        <MeshHeadingList>
          <MeshHeading>
            <DescriptorName UI="D008687" MajorTopicYN="Y">Metformin</DescriptorName>
          </MeshHeading>
          <MeshHeading>
            <DescriptorName UI="D003924" MajorTopicYN="Y">Diabetes Mellitus, Type 2</DescriptorName>
          </MeshHeading>
        </MeshHeadingList>
      </Article>
      <MedlineJournalInfo>
        <Country>United States</Country>
      </MedlineJournalInfo>
    </MedlineCitation>
    <PubmedData>
      <History>
        <PubMedPubDate PubStatus="pubmed">
          <Year>2021</Year>
          <Month>Jan</Month>
          <Day>15</Day>
        </PubMedPubDate>
      </History>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""

NO_ABSTRACT_XML = b"""<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">99999999</PMID>
      <Article>
        <ArticleTitle>Title only article.</ArticleTitle>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_parse_valid_article():
    articles = list(iter_articles_from_xml(SAMPLE_XML))
    assert len(articles) == 1
    a = articles[0]
    assert a["pmid"] == "12345678"
    assert "Metformin" in a["title"]
    assert "renal function" in a["abstract"]
    assert "Metformin" in a["mesh_terms"]
    assert a["pub_date"] is not None
    assert a["pub_date"].year == 2021
    assert len(a["content_hash"]) == 64


def test_article_without_abstract_skipped():
    articles = list(iter_articles_from_xml(NO_ABSTRACT_XML))
    assert len(articles) == 0


def test_content_hash_changes_when_content_changes():
    articles = list(iter_articles_from_xml(SAMPLE_XML))
    original_hash = articles[0]["content_hash"]

    modified_xml = SAMPLE_XML.replace(b"renal function", b"kidney function")
    articles2 = list(iter_articles_from_xml(modified_xml))
    assert articles2[0]["content_hash"] != original_hash


def test_content_hash_stable():
    articles1 = list(iter_articles_from_xml(SAMPLE_XML))
    articles2 = list(iter_articles_from_xml(SAMPLE_XML))
    assert articles1[0]["content_hash"] == articles2[0]["content_hash"]


def test_mesh_terms_list():
    articles = list(iter_articles_from_xml(SAMPLE_XML))
    assert isinstance(articles[0]["mesh_terms"], list)
    assert len(articles[0]["mesh_terms"]) == 2
